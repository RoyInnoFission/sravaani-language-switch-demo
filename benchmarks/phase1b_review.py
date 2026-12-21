"""Blind, local listening review. Only coded answers are saved under .local-demo."""
from itertools import islice
from pathlib import Path
import argparse
import json
import wave
from hashlib import sha256

from benchmarks.phase01 import panel

LOCAL = Path(".local-demo/phase1b")
LABELS = LOCAL/"review.json"
REVIEW = (2, 4, 6, 7)


def development(root):
    # Do not advance the generator into the held-out split.
    groups = list(islice(panel(root), 10))
    if len(groups) != 10 or sum(len(items) for _,items in groups) != 46:
        raise ValueError("Development selection changed")
    result = {}
    for i, items in groups:
        result[i+1] = {f"d{i+1:02}-{j}": p for j,(_,p,_) in enumerate(items,1)}
    return result


def manifest(groups):
    rows = {}
    for call in REVIEW:
        for key,path in groups[call].items():
            with wave.open(str(path),"rb") as f:
                ms = round(1000*f.getnframes()/f.getframerate())
            rows[key] = dict(ms=ms, label="unknown")
    # Local content binding prevents accidental reuse of labels on a changed panel.
    digest = sha256()
    for call in REVIEW:
        for key,path in groups[call].items():
            digest.update(key.encode())
            digest.update(sha256(path.read_bytes()).digest())
    return dict(binding=digest.hexdigest(), clips=rows, comparisons={})


def load(groups):
    current = manifest(groups)
    if not LABELS.exists():
        return current
    prior = json.loads(LABELS.read_text("utf8"))
    if prior["binding"] != current["binding"] or prior["clips"].keys() != current["clips"].keys():
        raise ValueError("Review panel changed")
    return prior


def confirmed(labels, group):
    return [k for k in group if labels["clips"].get(k,{}).get("label") == "patient"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("--listen",action="store_true")
    args = ap.parse_args()
    groups = development(args.root)
    labels = load(groups)
    LOCAL.mkdir(parents=True,exist_ok=True)

    def save():
        temp = LABELS.with_suffix(".tmp")
        temp.write_text(json.dumps(labels,indent=2),encoding="utf8")
        temp.replace(LABELS)

    save()
    print(len(labels["clips"]), "development clips. No automatic labels.")
    if not args.listen:
        return
    import winsound
    print("Use private headphones. No names or transcripts. Anchor each group to an independently")
    print("identified patient. If identity or speech is unclear, mark unknown. Ctrl+C pauses.")

    def ask(paths, choices):
        while True:
            for p in paths:
                winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
            answer = input(" / ".join(choices)+" / replay > ").strip().lower()
            if answer in choices:
                return answer

    for call in REVIEW:
        group = groups[call]
        print("Call", call)
        for key,path in group.items():
            row = labels["clips"][key]
            if row["label"] != "unknown":
                continue
            print(key, row["ms"], "ms")
            row["label"] = ask([path], ("patient","other","mixed","no_speech","unknown"))
            save()
    # Only explicit listener judgments can create a different-speaker trial.
    for i,call in enumerate(REVIEW):
        patients = confirmed(labels,groups[call])
        long = [k for k in patients if labels["clips"][k]["ms"] >= 1000]
        if len(long) < 2:
            continue
        for other in REVIEW[i+1:]:
            candidates = confirmed(labels,groups[other])
            if not candidates:
                continue
            probe = max(candidates,key=lambda k: labels["clips"][k]["ms"])
            key = "|".join([*long[:2],probe])
            print("Two verified reference clips, then probe. Is the probe speaker different?")
            labels["comparisons"][key] = ask([groups[call][k] for k in long[:2]] +
                                              [groups[other][probe]], ("different","same","unknown"))
            save()


if __name__ == "__main__":
    main()
