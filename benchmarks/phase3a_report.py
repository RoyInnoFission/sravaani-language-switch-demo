"""Summarize a completed private replay without reading waveforms or loading models."""
import json
from statistics import mean

import numpy as np

from benchmarks.phase3a import LOCAL, summary


def report(data):
    if not data.get("complete"):
        raise ValueError("Partial replay")
    trials = data["trials"]
    arms = ["A", "B", "C", "D", "E", "fresh", "reset"]
    print("Sources, elapsed seconds, peak MiB", data["clips"], data["seconds"], data["peak_mib"])
    print("Opening", data["opening"])
    print("Reference panels", data["panels"])
    print("Panel condition duration voiced_ms | text A B C D E fresh reset | B events |",
          "C D fresh reset [retained %, gain dB, SI-SDR, improvement, background dB]")
    for r in trials:
        text = [int(r[k]["text"]) if "text" in r.get(k, {}) else "-" for k in arms]
        values = []
        for k in ("C", "D", "fresh", "reset"):
            row = r.get(k, {})
            kept = 100 * row["preserved"] / row["supported"] if row.get("supported") else None
            metrics = [kept] + [row.get(t) for t in
                                ("gain_db", "sisdr", "improvement", "background_projection_db")]
            values.append(" ".join("-" if n is None else f"{n:.2f}" for n in metrics))
        events = {k:v for k,v in r["B"]["events"].items() if k != "packets"}
        print(r["panel"], r["condition"], r["seconds"], r["voiced_ms"], text, events, *values, sep=" | ")
    print("C/E equal, observer ready at flush, trials",
          sum(r["identical_ce"] for r in trials),
          sum(r["E"]["observer_done"] for r in trials), len(trials))
    for panel in range(len(data["panels"])):
        for name in ("patient", "patient_flagged", "quiet", "other", "crop", "mix"):
            rows = [r for r in trials if r["panel"] == panel and
                    (r["condition"] == name or r["condition"].rstrip("-0123456789") == name)]
            if not rows:
                continue
            print(panel, name, len(rows), "ECAPA/WeSpeaker mean",
                  np.mean([r["E"]["cosines"] for r in rows], axis=0).round(3))
            for k in ("C", "D", "fresh", "reset"):
                samples = [r[k] for r in rows if "text" in r.get(k, {})]
                support = sum(s.get("supported", 0) for s in samples)
                if support:
                    print(k, "retention %", round(100*sum(s["preserved"] for s in samples)/support, 2))
                for metric in ("improvement", "background_projection_db"):
                    numbers = [s[metric] for s in samples if metric in s]
                    if numbers:
                        print(k, metric, round(mean(numbers), 2))
    for k in arms[:5]:
        rows = [r for r in trials if "work" in r[k]]
        if not rows:
            continue
        duration = sum(r["seconds"] for r in rows)
        work = sum(r[k]["work"] for r in rows)
        print(k, "audio s, work s, active RTF", round(duration, 2), round(work, 3), round(work/duration, 3))
        if k == "A":
            print("decode ms", summary([r[k]["work"]*1000 for r in rows]))
        elif k == "B":
            print("final delay ms", summary([r[k]["finish_ms"] for r in rows]))
        else:
            print(data["timing"][k], "process CPU s", round(sum(r[k]["cpu"] for r in rows), 3),
                  "flush ms", summary([r[k]["tail_ms"] for r in rows]),
                  "decode ms", summary([r[k]["decode_ms"] for r in rows]))


if __name__ == "__main__":
    report(json.loads((LOCAL/"results.json").read_text()))
