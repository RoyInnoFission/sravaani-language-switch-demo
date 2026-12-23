import json
import numpy as np
from .number_engine import ROOT, MODEL, session
import unicodedata
from functools import lru_cache
import onnx
from onnx import numpy_helper


def normalize(s):
    return unicodedata.normalize("NFC", s.casefold().strip())


@lru_cache(maxsize=1)
def vocab():
    pairs = [
        line.rsplit("\t", 1)
        for line in (MODEL / "bpe.vocab").read_text("utf8").splitlines()
    ]
    return {
        normalize(p): (i, float(w)) for i, (p, w) in enumerate(pairs) if 256 < i < 16214
    }


def pieces(s):
    v = vocab()
    s = "▁" + normalize(s).replace(" ", "▁")
    best = [(0, ())]
    for j in range(1, len(s) + 1):
        choices = []
        for i in range(j):
            if best[i] and s[i:j] in v:
                tok, score = v[s[i:j]]
                choices.append((best[i][0] + score, best[i][1] + (tok,)))
        best.append(max(choices) if choices else None)
    if best[-1] is None:
        raise ValueError("Unsupported phrase " + s)
    return best[-1][1]


def projections(model):
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}

    def weights(idx):
        k = f"onnx::MatMul_{idx}"
        return (
            arrays[k + "_quantized"].astype(np.float32) - arrays[k + "_zero_point"]
        ) * arrays[k + "_scale"]

    return (
        weights(25),
        arrays["j.enc.bias"],
        weights(26),
        arrays["j.pred.bias"],
        weights(27),
        arrays["j.joint_net.2.bias"],
    )


def predict(prefixes, parents, ids):
    dec = session("decoder")
    n = len(prefixes)
    h = np.zeros((n, 640), dtype=np.float32)
    c = np.zeros_like(h)
    pred = np.zeros_like(h)
    for depth in range(len(prefixes[-1]) + 1):
        rows = np.array([j for j, p in enumerate(prefixes) if len(p) == depth])
        prev = parents[rows]
        output, _, hy, cy = dec.run(
            None,
            dict(
                targets=ids[rows, None].astype("int32"),
                target_length=np.ones(len(rows), "int32"),
                states_c_in=c[prev][None],
                **{"states.1": h[prev][None]},
            ),
        )
        pred[rows] = output[:, :, 0]
        h[rows] = hy[0]
        c[rows] = cy[0]
    return pred


class Search:
    def __init__(self, language="bn", config=None):
        profile = (
            config
            or json.loads((ROOT / "number_profiles.json").read_text(encoding="utf8"))[
                language
            ]
        )
        self.words = profile["words"]
        labels = {}
        paths = set([()])
        for i, word in enumerate(self.words):
            for phrase in [word] + profile["aliases"].get(str(i), []):
                seq = pieces(phrase)
                if seq in labels and labels[seq][0] != i:
                    raise ValueError("Ambiguous vocabulary")
                labels[seq] = (i, phrase)
                paths.update(seq[: j + 1] for j in range(len(seq)))
        self.paths = sorted(paths, key=lambda p: (len(p), p))
        ids = np.array([seq[-1] if seq else 16384 for seq in self.paths])
        self.tokens, self.index = np.unique(ids, return_inverse=True)
        self.parents = np.array([self.paths.index(seq[:-1]) for seq in self.paths])
        self.finals = np.array([self.paths.index(p) for p in labels])
        self.values = np.array([v for v, s in labels.values()])
        self.variants = [s for v, s in labels.values()]
        self.depth = np.array([len(p) for p in self.paths])
        self.layers = [
            np.where(self.depth == d)[0] for d in range(1, max(self.depth) + 1)
        ]
        self.ew, self.eb, pw, pb, jw, jb = projections(
            onnx.load(str(MODEL / "joiner.int8.onnx"))
        )
        self.pred = predict(self.paths, self.parents, ids) @ pw + pb
        cols = np.r_[self.tokens, 16385:16390]
        self.jw = np.ascontiguousarray(jw[:, cols])
        self.jb = jb[cols]
        self.bonus = profile.get("token_bonus", 1.65)

    def logits(self, z):
        e = z @ self.ew + self.eb
        h = e[:, None, :] + self.pred[None, :, :]
        np.maximum(h, 0, out=h)
        scores = (h.reshape(-1, 640) @ self.jw).reshape(
            len(z), len(self.paths), -1
        ) + self.jb
        return scores

    def align(self, scores, bp=0.0, dur=1.0, bonus=0.0):
        # Max-product alignment on a prefix tree. Blank and nonblank share duration scores.
        nt, nodes, _ = scores.shape
        logits = scores[:, :, :-5].copy()
        logits[:, :, -1] -= bp
        logits -= logits.max(axis=2, keepdims=True)
        logits -= np.log(np.exp(logits).sum(axis=2, keepdims=True))
        duration = scores[:, :, -5:]
        duration = (
            duration - np.logaddexp.reduce(duration, axis=2, keepdims=True)
        ) * dur
        blank = logits[:, :, -1]
        emit = logits[:, self.parents, self.index] + bonus
        cost = np.full((nt + 4, nodes), -1e6, np.float32)
        cost[0, 0] = 0
        for t in range(nt):
            row = cost[t]
            for layer in self.layers:
                parent = self.parents[layer]
                row[layer] = np.maximum(
                    row[layer], row[parent] + emit[t, layer] + duration[t, parent, 0]
                )
            later = row[None, :] + duration[t, :, 1:].T
            dest = np.maximum(later + blank[t], cost[t + 1 : t + 5])
            dest[:, 1:] = np.maximum(
                dest[:, 1:], later[:, self.parents[1:]] + emit[t, 1:]
            )
            cost[t + 1 : t + 5] = dest
        return cost[nt:].max(0)

    def rank(self, z):
        # Maximize over spellings before comparing two *distinct* values.
        cost = self.align(self.logits(z))
        v = cost[self.finals] + self.bonus * self.depth[self.finals]
        scores = np.full(len(self.words), -np.inf)
        np.maximum.at(scores, self.values, v)
        first, second = np.argsort(scores)[-2:][::-1]
        return (
            int(first),
            float(scores[first]),
            float(scores[first] - scores[second]),
            float(cost[0]),
        )
