"""Score the known joins in the FLEURS fixtures after running demo.py."""
import argparse
import json
from pathlib import Path
import unicodedata

import soundfile as sf


def words(text):
    clean = "".join(" " if unicodedata.category(c).startswith("P") else c
                    for c in unicodedata.normalize("NFC", text))
    return clean.casefold().split()


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        previous, row = row, [i]
        for j, guess in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (word != guess)))
    return row[-1]


def reference_for(folder, lang):
    saved = folder / (lang + "-reference.txt")
    if saved.is_file():
        return saved.read_text(encoding="utf-8")
    return json.loads((folder / (lang + ".json")).read_text(encoding="utf-8"))[3]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    failures = []
    for row in report["recordings"]:
        file = Path(row["file"])
        sequence = file.stem.removesuffix("-pcm").split("-")
        if not all(k in {"hi", "bn"} for k in sequence):
            cli.error(f"Unknown fixture name {file.name}")
        expected = []
        elapsed = 0
        for language in sequence[:-1]:
            info = sf.info(file.parent / (language + "-pcm.wav"))
            elapsed += info.frames / info.samplerate
            expected.append(elapsed)
        switches = [e for e in row["events"] if e["type"] == "switch"]
        labels = [row["initial_language"]] + [e["to"] for e in switches]
        print(f"{file.name}: expected {' -> '.join(sequence)}, detected {' -> '.join(labels)}")
        reference = words(" ".join(reference_for(file.parent, lang) for lang in sequence))
        actual = words(" ".join(e["text"] or "" for e in row["events"] if e["type"] == "span"))
        errors = edit_distance(reference, actual)
        print(f"  WER {errors}/{len(reference)} = {errors/len(reference):.1%}")
        if sequence != labels:
            failures.append(file.name)
            continue
        for truth, event in zip(expected, switches, strict=True):
            boundary = event["boundary_s"]
            print(f"  join {truth:.3f}s, detected {boundary:.3f}s, error {boundary-truth:+.3f}s,"
                  f" evidence confirmed {event['confirmed_at_s']-truth:+.3f}s after join")
    if failures:
        raise SystemExit("Language sequence differed for " + ", ".join(failures))


if __name__ == "__main__":
    main()
