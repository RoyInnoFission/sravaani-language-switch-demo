"""Private blind transcription and aggregate Bengali scoring. Use headphones."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

from benchmarks.phase2b_review import development, reviews

LOCAL = Path(".local-demo/phase4a")
PANEL = LOCAL/"blind.json"


def select(groups, labels):
    items = [(k, p) for group in groups.values() for k,p in group.items()
             if labels["clips"][k]["label"] == "patient"]
    # Preserve all sub-second replies, one long sample and chronological playback.
    ordered = sorted(items, key=lambda item: labels["clips"][item[0]]["ms"])
    keys = {k for k,_ in ordered[:19] + ordered[-1:]}
    return {k:p for k,p in items if k in keys}


def prepare(groups, labels):
    paths = select(groups, labels)
    digest = sha256()
    for k,p in paths.items():
        digest.update(k.encode())
        digest.update(sha256(p.read_bytes()).digest())
    panel = dict(binding=digest.hexdigest(), rows={k:dict(ms=labels["clips"][k]["ms"],
                 language=None, reference=None, category=None) for k in paths})
    if PANEL.exists():
        saved = json.loads(PANEL.read_text("utf8"))
        if saved["binding"] != panel["binding"] or saved["rows"].keys() != paths.keys():
            raise ValueError("Blind selection changed")
        panel = saved
    return paths, panel


def save(panel):
    LOCAL.mkdir(exist_ok=True, parents=True)
    tmp = PANEL.with_suffix(".tmp")
    tmp.write_text(json.dumps(panel, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(PANEL)


def listen(paths, panel):
    import winsound
    for i,(k,p) in enumerate(paths.items(), 1):
        row = panel["rows"][k]
        if row["language"] is not None:
            continue
        print(i, "of", len(paths), row["ms"], "ms. Enter repeats, '-' skips, Ctrl+C pauses.")
        while True:
            winsound.PlaySound(str(p), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
            ref = input("Exact words in original script > ").strip()
            if ref:
                break
        if ref == "-":
            row["language"] = "skip"
        else:
            lang = input("Enter for Bengali, m mixed, o other > ").strip().lower()
            if lang not in ("", "m", "o"):
                raise ValueError("Invalid language")
            category = input("Optional tag y yes/no, n name, d digits/date, h hesitation > ").strip()
            if category not in ("", "y", "n", "d", "h"):
                raise ValueError("Invalid category")
            row.update(reference=ref, language={"":"bn", "m":"mixed", "o":"other"}[lang],
                       category=category or None)
        save(panel)


def tokens(text):
    text = unicodedata.normalize("NFC", text.casefold())
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()


def edits(ref, hyp):
    # Minimum Levenshtein path, preferring diagonal, deletion, insertion on ties.
    prev = [(j, 0, j, 0) for j in range(len(hyp)+1)]
    for i,r in enumerate(ref, 1):
        curr = [(i, i, 0, 0)]
        for j,h in enumerate(hyp, 1):
            cost,d,ins,s = prev[j-1]
            diag = (cost+(r!=h), d, ins, s+(r!=h))
            cost,d,ins,s = prev[j]
            drop = (cost+1, d+1, ins, s)
            cost,d,ins,s = curr[-1]
            add = (cost+1, d, ins+1, s)
            curr.append(min(diag, drop, add, key=lambda v:v[0]))
        prev = curr
    return prev[-1]


def score(panel, data):
    if not data["complete"]:
        raise ValueError("Partial replay")
    if data.get("binding") != panel["binding"]:
        raise ValueError("Review and replay mismatch")
    rows = {r["key"]:r for r in data["rows"] if r["kind"] == "patient"}
    for mode in "ABCDEP":
        total = Counter()
        for k,review in panel["rows"].items():
            if review["language"] != "bn" or not review["reference"]:
                continue
            r = tokens(review["reference"])
            if not r:
                continue
            h = tokens(rows[k][mode]["provisional"])
            w,d,i,s = edits(r,h)
            chars = "".join(r)
            e = edits(chars, "".join(h))[0]
            total.update(clips=1, words=len(r), errors=w, deletions=d, insertions=i,
                         substitutions=s, characters=len(chars), char_errors=e,
                         first=int(r[:1] == h[:1]), last=int(r[-1:] == h[-1:]))
        if total:
            print(mode, dict(total), "WER", total["errors"]/total["words"],
                  "CER", total["char_errors"]/total["characters"])
        else:
            print(mode, "No independent Bengali references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--listen", action="store_true")
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    groups = development(args.root)
    paths, panel = prepare(groups, reviews(groups))
    save(panel)
    print(len(paths), "blind clips,", sum(r["ms"] for r in panel["rows"].values())/1000, "seconds")
    if args.listen:
        listen(paths, panel)
    elif args.score:
        score(panel, json.loads((LOCAL/"private.json").read_text("utf8")))
