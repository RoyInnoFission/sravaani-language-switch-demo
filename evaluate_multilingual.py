"""Frozen-head evaluation: unseen English controls, Kathbath regression, six join directions."""
import hashlib
import itertools
import json
import time

import numpy as np

from acoustic_classifier import LAB, ROOT, RATE, read_wav
from evaluate import words, edit_distance
from playback.live_decoder import LiveModel, Stream


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def run(model, pcm, initial, chunked=False):
    stream = Stream(model, initial)
    if not chunked:
        return stream.feed(pcm.tobytes(), final=True)["committed"]
    committed = []
    for at in range(0,len(pcm),15360):
        output = stream.feed(pcm[at:at+15360].tobytes(), final=at+15360>=len(pcm))
        committed.extend(output["committed"])
    return committed


def changes(spans, initial):
    result = []
    previous = initial
    for span in spans:
        if span["language"] != previous:
            result.append((span["start"], previous, span["language"]))
        previous = span["language"]
    return result


def main():
    start = time.monotonic()
    model = LiveModel()
    rows = []
    en = read(ROOT / ".local-demo/english/test.json")
    kath = read(LAB / "references.json")
    controls = {lang: [] for lang in model.languages}
    for row in en:
        controls["en"].append((row,ROOT / row["path"]))
    for row in kath:
        if row["kind"] == "control":
            controls[row["lang"]].append((row,LAB / "audio" / (row["id"] + ".wav")))
    for lang, cases in controls.items():
        for row, path in cases:
            pcm = read_wav(path)
            spans = run(model,pcm,lang)
            reference = words(row["text"])
            hypothesis = words(" ".join(s["text"] for s in spans))
            rows.append(dict(id=row["id"],kind="control",language=lang,spans=spans,
                changes=changes(spans,lang),word_errors=edit_distance(reference,hypothesis),words=len(reference),
                duration_s=len(pcm)/RATE,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            print("control",lang,row["id"],len(rows[-1]["changes"]),flush=True)
    for first, second in itertools.permutations(model.languages, 2):
        a, b = controls[first][0], controls[second][1]
        pcm_a, pcm_b = read_wav(a[1]), read_wav(b[1])
        pcm = np.concatenate((pcm_a,pcm_b))
        spans = run(model,pcm,first,chunked=True)
        predicted = changes(spans,first)
        truth = len(pcm_a)/RATE
        correct = [abs(at-truth) for at,old,new in predicted if (old,new)==(first,second)]
        reference = words(a[0]["text"]+" "+b[0]["text"])
        hypothesis = words(" ".join(s["text"] for s in spans))
        rows.append(dict(id=first+"-"+second,kind="synthetic_join",source_ids=[a[0]["id"],b[0]["id"]],
            reference_s=truth,spans=spans,changes=predicted,within_half_second=bool(correct and min(correct)<=.5),
            word_errors=edit_distance(reference,hypothesis),words=len(reference),duration_s=len(pcm)/RATE))
        print("join",first,second,rows[-1]["within_half_second"],flush=True)
    for row in kath:
        if row["kind"] != "mixed":
            continue
        pcm = read_wav(LAB / "audio" / (row["id"] + ".wav"))
        spans = run(model,pcm,row["lang"])
        predicted = changes(spans,row["lang"])
        used = set()
        tp = 0
        for ref in row["references"]:
            candidates = [(abs(at-ref["at"]),i) for i,(at,old,new) in enumerate(predicted)
                          if i not in used and (old,new)==(ref["from"],ref["to"])]
            if candidates and min(candidates)[0] <= .5:
                used.add(min(candidates)[1]); tp += 1
        rows.append(dict(id=row["id"],kind="natural_hi_bn",spans=spans,changes=predicted,
                         tp=tp,fp=len(predicted)-tp,fn=len(row["references"])-tp,duration_s=len(pcm)/RATE))
        print("natural",row["id"],tp,"/",len(row["references"]),flush=True)
    summary = {lang:{"controls":sum(r["kind"]=="control" and r.get("language")==lang for r in rows),
        "false_switches":sum(len(r["changes"]) for r in rows if r["kind"]=="control" and r["language"]==lang),
        "word_errors":sum(r["word_errors"] for r in rows if r["kind"]=="control" and r["language"]==lang),
        "words":sum(r["words"] for r in rows if r["kind"]=="control" and r["language"]==lang)} for lang in model.languages}
    summary["synthetic_joins"] = dict(matched=sum(r.get("within_half_second",False) for r in rows),total=6)
    summary["natural_hi_bn"] = {key:sum(r[key] for r in rows if r["kind"]=="natural_hi_bn") for key in ("tp","fp","fn")}
    report = dict(summary=summary,recordings=rows,elapsed_s=round(time.monotonic()-start,2),
        probe_sha256=hashlib.sha256((ROOT/"assets/probe-hi-bn-en.npz").read_bytes()).hexdigest(),
        note="Pilot only. English joins are concatenated different-speaker recordings; no natural Indian-English or telephone claim. Word errors include route and decode errors.")
    (ROOT / "assets/english-evaluation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
