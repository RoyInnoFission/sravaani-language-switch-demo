"""NVIDIA NeMo 2.5.0 CTC word spotting for SraVaani's ONNX frame scores.

context_graph_ctc and ctc_based_word_spotter come from the Apache-2.0
nemo_toolkit 2.5.0 wheel. Only the spotter's graph import was relocated.
"""
from pathlib import Path
from threading import Lock

import numpy as np

from .context_graph_ctc import ContextGraphCTC
from .ctc_based_word_spotter import run_word_spotter


class WordSpotter:
    @classmethod
    def load(cls, path, sp):
        terms = {}
        for number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
            term = line.strip()
            if not term or term.startswith("#"):
                continue
            ids = tuple(sp.encode(term))
            if not ids or sp.unk_id() in ids:
                raise ValueError(f"{path}:{number}: term cannot be encoded by the ASR tokenizer")
            if ids in terms and terms[ids] != term:
                raise ValueError(f"{path}:{number}: same acoustic spelling as {terms[ids]!r}")
            terms[ids] = term
        return cls(sp, terms) if terms else None

    def __init__(self, sp, terms):
        self.sp = sp
        self.blank = sp.get_piece_size()
        self.graph = ContextGraphCTC(blank_id=self.blank)
        # Insert shorter prefixes first so each terminal node keeps its label.
        self.graph.add_to_graph([(terms[ids], [ids]) for ids in sorted(terms, key=len)])
        self.lock = Lock()  # NeMo uses temporary per-node state during pruning.

    @property
    def tokenizer(self):
        return self

    def ids_to_tokens(self, ids):
        return [self.sp.id_to_piece(i) for i in ids]

    def decode_match(self, scores, allowed, render=str, *, matches=None):
        """Return merged text only for hits overlapping a greedy word in time."""
        if not len(scores):
            return None
        shifted = scores - scores.max(axis=1, keepdims=True)
        probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        blocked = np.ones(probs.shape[1], dtype=bool)
        blocked[allowed] = False
        probs[:, blocked] = -np.inf
        with self.lock:
            hits = run_word_spotter(probs, self.graph, self, blank_idx=self.blank,
                                    beam_threshold=7.0, cb_weight=1.0, ctc_ali_token_weight=0.5)
        if not hits:
            return None
        # Preserve SentencePiece decoding (including separate word-boundary
        # tokens). Insert preferred spelling only at an overlapping whole word.
        words = []
        previous = self.blank
        for frame, idx in enumerate(probs.argmax(axis=1).tolist()):
            if idx != self.blank:
                if idx != previous:
                    if not words or self.sp.id_to_piece(idx).startswith("▁"):
                        words.append([frame, frame, []])
                    words[-1][2].append(idx)
                words[-1][1] = frame
            previous = idx
        output = []
        cursor = 0
        for hit in sorted(hits, key=lambda h: h.start_frame):
            overlap = [i for i, (left, right, _) in enumerate(words)
                       if min(right, hit.end_frame) - max(left, hit.start_frame) + 1 > .3 * (right-left+1)]
            if not overlap or overlap[0] < cursor:
                continue
            output.append(render(self.sp.decode([t for _, _, ids in words[cursor:overlap[0]] for t in ids])))
            output.append(hit.word)
            if matches is not None:
                matches.append(hit.word)
            cursor = overlap[-1] + 1
        if not cursor:
            return None
        output.append(render(self.sp.decode([t for _, _, ids in words[cursor:] for t in ids])))
        return " ".join(part for part in output if part)
