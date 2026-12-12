"""Fit a three-language probe; select transition cost on development audio only."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from acoustic_classifier import LAB, ROOT, RATE, acoustic_features, boundaries, decode_path, read_wav, score_features, transition_cost
from sravaani import SraVaani

LANGUAGES = ("hi", "bn", "en")
ENGLISH = ROOT / ".local-demo/english"
ASSETS = ROOT / "assets"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def feature(model, path, train=False):
    cache = ENGLISH / "features"
    cache.mkdir(exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    dest = cache / (digest + ("-train" if train else "-full") + ".npz")
    if not dest.exists():
        result = acoustic_features(model, read_wav(path), max_active=8 if train else None)
        x, active = (result, np.ones(len(result), bool)) if train else result
        np.savez_compressed(dest, x=x, active=active)
    with np.load(dest, allow_pickle=False) as data:
        return data["x"], data["active"]


def data_rows():
    old = read(LAB / "fit.json")
    train_ids = set(old["train_ids"])
    calibration = set(old["calibration_speakers"])
    rows = [{**r, "path": str((LAB / "audio" / (r["id"] + ".wav")).relative_to(ROOT)),
             "split": "train" if r["id"] in train_ids else "dev"}
            for r in read(LAB / "train.json") if r["id"] in train_ids or r["speaker"] in calibration]
    rows += read(ENGLISH / "manifest.json")
    return rows


def main():
    start = time.monotonic()
    rows = data_rows()
    model = SraVaani(ROOT / "models/sravaani_onnx")
    x, y = [], []
    train = [r for r in rows if r["split"] == "train"]
    for i, row in enumerate(train):
        old_cache = LAB / "features" / (row["id"] + "-train.npz")
        if row["lang"] != "en" and old_cache.exists():
            with np.load(old_cache, allow_pickle=False) as cached:
                vector = cached["x"]
        else:
            vector, _ = feature(model, ROOT / row["path"], True)
        if len(vector):
            x.append(vector)
            y.extend([LANGUAGES.index(row["lang"])] * len(vector))
        if (i+1) % 25 == 0:
            print("Encoded", i+1, "/", len(train), flush=True)
    x = np.concatenate(x)
    scale = StandardScaler().fit(x)
    with threadpool_limits(limits=1):
        fit = LogisticRegression(C=.02, class_weight="balanced", max_iter=1000).fit(scale.transform(x), y)
    assert fit.classes_.tolist() == list(range(3))
    coef = (fit.coef_ / scale.scale_).T.astype("float32")
    bias = (fit.intercept_ - scale.mean_ @ coef).astype("float32")
    with np.load(LAB / "probe-dev-f1.npz", allow_pickle=False) as old:
        probe = dict(coef=coef,bias=bias,legacy_coef=old["coef"],legacy_bias=old["bias"],
                     penalty=old["penalty"],languages=np.array(LANGUAGES))
    dev = []
    mono = {lang: [] for lang in LANGUAGES}
    for row in (r for r in rows if r["split"] == "dev"):
        path = ROOT / row["path"]
        vector, active = feature(model, path)
        dev.append((score_features(vector,probe), active, row["lang"], []))
        mono[row["lang"]].append(row)
    # Concatenate disjoint development recordings; these are synthetic joins,
    # not naturally code-switched utterances. Test recordings never select cost.
    import soundfile as sf
    for first in LANGUAGES:
        for second in LANGUAGES:
            if first == second:
                continue
            a = read_wav(ROOT / mono[first][0]["path"])
            b = read_wav(ROOT / mono[second][1]["path"])
            path = ENGLISH / f"dev-{first}-{second}.wav"
            sf.write(path, np.concatenate((a, b)), RATE, subtype="PCM_16")
            vector, active = feature(model, path)
            dev.append((score_features(vector,probe), active, first, [(len(a)/RATE, first, second)]))
    grid = []
    for cost in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20):
        probe["english_penalty"] = np.array(cost)
        tp = fp = fn = mono_fp = 0
        for scores, active, initial, refs in dev:
            changes = boundaries(decode_path(scores, active, initial, transition_cost(probe), LANGUAGES), initial, LANGUAGES)
            used = set()
            for when, old, new in refs:
                candidates = [(abs(at/RATE-when), i) for i,(at,prev,nxt) in enumerate(changes)
                              if i not in used and (prev,nxt) == (old,new)]
                if candidates and min(candidates)[0] <= .5:
                    used.add(min(candidates)[1]); tp += 1
                else:
                    fn += 1
            fp += len(changes)-len(used)
            if not refs:
                mono_fp += len(changes)
        grid.append(dict(penalty=cost, tp=tp, fp=fp, fn=fn, mono_fp=mono_fp, f1=2*tp/max(1,2*tp+fp+fn)))
    selected = max(grid, key=lambda r: (-r["mono_fp"], r["f1"], -r["fp"], r["penalty"]))
    ASSETS.mkdir(exist_ok=True)
    dest = ASSETS / "probe-hi-bn-en.npz"
    probe["english_penalty"] = np.array(selected["penalty"])
    np.savez(dest, **probe)
    report = dict(languages=LANGUAGES, train_recordings=len(train), windows=np.bincount(y).tolist(),
                  architecture="English-vs-Indic gate with preserved sensitive Hindi/Bengali probe",
                  hindi_bengali_penalty=float(probe["penalty"]), english_penalty=selected["penalty"],
                  legacy_probe_sha256=hashlib.sha256((LAB/"probe-dev-f1.npz").read_bytes()).hexdigest(),
                  train_ids=[r["id"] for r in train], development_ids=[r["id"] for r in rows if r["split"]=="dev"],
                  grid=grid, selected=selected, probe_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                  elapsed_s=round(time.monotonic()-start,2),
                  limitations="Small pilot; English FLEURS versus Indic Kathbath introduces corpus confounding. No natural English code-switch training. Official FLEURS splits; existing Kathbath speaker split preserved.")
    (ASSETS / "probe-hi-bn-en-fit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (ASSETS / "english-sources.json").write_text(json.dumps(read(ENGLISH / "manifest.json"), indent=2), encoding="utf8")
    print(json.dumps({"selected":selected,"elapsed_s":report["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
