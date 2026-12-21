"""Local supplement for naturally sparse speech, separate from artificial crops."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

from benchmarks.phase2b import (ENROLL, Encoders, LOCAL, centroid, development, pair, read_clip,
                               reviews, trial_keys, verify_pins, voice_mask, bounds)


def candidates(keys,durations):
    short = [k for k in keys if 0<durations[k]<ENROLL]
    long = [k for k in keys if durations[k]>=ENROLL]
    if len(short)>=2 and long:
        return short[:2],long[0]
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    timer = threading.Timer(120,lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    from faster_whisper.vad import get_vad_model
    verify_pins()
    groups = development(args.root)
    patients,_ = trial_keys(groups,reviews(groups))
    data = json.loads((LOCAL/"extended.json").read_text("utf8"))
    durations = {s["source"]:int(s["voiced_ms"]*16) for s in data["sources"]}
    vad,enc = get_vad_model(),Encoders()
    lines = ["# Natural short-support references", "",
             "Two independently confirmed patient recordings with less than 650 ms each of estimated speech. "
             "The separate query is the first other confirmed same-patient recording with ≥650 ms support. "
             "Reference selection can use later audio. No live enrollment, thresholding or authorization.", "",
             "| Source lengths ms | Voiced ms | Query voiced ms | First | Second | Centroid | Feature stack |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for i,keys in patients.items():
        trial = candidates(keys,durations)
        if not trial:
            continue
        refs,q = trial
        views = {}
        lengths = {}
        for key in [*refs,q]:
            pcm = read_clip(groups[i][key])
            mask = voice_mask(pcm,vad)
            left,right = bounds(mask,min(len(mask),48000))
            views[key] = enc.view(key,pcm[left:right],mask[left:right])
            if views[key].voiced!=durations[key]:
                raise ValueError("Inconsistent duration estimate")
            lengths[key] = len(pcm)/16
        a,b = [views[k] for k in refs]
        query = views[q]
        scores = [pair(a,query)["C"],pair(b,query)["C"],
                  centroid([a,b],[a.voiced,b.voiced])@query.fused.joint,
                  enc.feature_pool([a,b]).joint@query.fused.joint]
        columns = [" / ".join(str(lengths[k]) for k in refs),
                   " / ".join(str(durations[k]/16) for k in refs),str(query.voiced/16)]
        lines.append("| "+" | ".join(columns+[f"{s:.3f}" for s in scores])+" |")
    lines.extend(["","Scores are centered 40:60 cosine. Neither a matching negative control nor repeated "
                  "independent queries are available for these exact short-reference pairs. "
                  "This cannot establish profile stability or safety.", "",
                  f"Elapsed {time.perf_counter()-start:.2f} seconds."])
    (LOCAL/"short.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    timer.cancel()


if __name__=="__main__":
    main()
