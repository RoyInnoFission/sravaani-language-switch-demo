"""Private optional listening panel. No predictions, patient details or free text."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import wave

from benchmarks.phase1b_review import development, load

LOCAL = Path(".local-demo/phase2b")
PANEL = LOCAL/"review.json"
CHOICES = ("patient","other","mixed","no_speech","unknown")


def extra(groups, prior):
    rows = {}
    digest = sha256()
    for group in groups.values():
        for key,path in group.items():
            if key in prior["clips"]:
                continue
            with wave.open(str(path),"rb") as f:
                ms = round(f.getnframes()*1000/f.getframerate())
            rows[key] = dict(ms=ms,label="unknown")
            digest.update(key.encode())
            digest.update(sha256(path.read_bytes()).digest())
    if len(rows)>30:
        raise ValueError("Review cap exceeded")
    current = dict(binding=digest.hexdigest(),clips=rows,comparisons={})
    if PANEL.exists():
        recorded = json.loads(PANEL.read_text("utf8"))
        if recorded["binding"]!=current["binding"] or rows.keys()!=recorded["clips"].keys():
            raise ValueError("Panel changed")
        return recorded
    return current


def reviews(groups):
    first = load(groups)
    rest = extra(groups,first)
    return {part:{**first[part],**rest[part]} for part in ("clips","comparisons")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--listen",action="store_true")
    args = parser.parse_args()
    groups = development(args.root)
    data = extra(groups,load(groups))
    LOCAL.mkdir(parents=True,exist_ok=True)

    def save():
        pending = PANEL.with_suffix(".tmp")
        pending.write_text(json.dumps(data,indent=2),encoding="utf8")
        pending.replace(PANEL)

    save()
    print(len(data["clips"]),"recordings in the additional development panel")
    if not args.listen:
        return
    import winsound
    paths = {k:p for group in groups.values() for k,p in group.items() if k in data["clips"]}

    def ask(keys,options):
        while True:
            for k in keys:
                winsound.PlaySound(str(paths[k]),winsound.SND_FILENAME|winsound.SND_NODEFAULT)
            reply = input(" / ".join(options)+" / replay > ").strip().lower()
            if reply in options:
                return reply

    print("Private headphones only. Confirm the same patient within each group independently.")
    print("If unsure, mark unknown. No names or transcripts. Ctrl+C pauses.")
    banks = []
    for group in groups.values():
        for k in group:
            if k in paths and data["clips"][k]["label"]=="unknown":
                print(k,data["clips"][k]["ms"],"ms")
                data["clips"][k]["label"] = ask([k],CHOICES)
                save()
        patients = [k for k in group if k in paths and data["clips"][k]["label"]=="patient"]
        if patients:
            banks.append(sorted(patients,key=lambda k:-data["clips"][k]["ms"]))
    for i,bank in enumerate(banks):
        if len(bank)<2 or len(banks)<2:
            continue
        trial = bank[:2]+[banks[(i+1)%len(banks)][0]]
        name = "|".join(trial)
        if data["comparisons"].get(name,"unknown")=="unknown":
            print("Two same-patient references then a probe. Is the probe a different speaker?")
            data["comparisons"][name] = ask(trial,("different","same","unknown"))
            save()


if __name__=="__main__":
    main()
