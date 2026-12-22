"""Print only aggregate measures from the private Phase 4A replay."""
from collections import Counter
import json
from pathlib import Path

import numpy as np


def pct(items):
    return " / ".join(f"{v:.1f}" for v in np.percentile(items, [50,95])) if items else "—"


def count(rows, mode):
    return sum(bool(r[mode]["provisional"]) for r in rows)


def table(data):
    if not data["complete"]:
        raise ValueError("Incomplete run")
    rows = data["rows"]
    patient = [r for r in rows if r["kind"] == "patient"]
    other = [r for r in rows if r["kind"] == "other"]
    short = [r for r in patient if r["n"] < 16000]
    long = [r for r in patient if r["n"] >= 5*16000]
    duration = sum(r["n"] for r in patient)/16000
    print("# Phase 4A measured development aggregates\n")
    print(f'{data["clips"]} patient sources, {duration:.2f} s, {len(rows)} paired trials, '
          f'{data["seconds"]} s elapsed, {data["peak"]} MiB process peak.\n')
    print("## Nonempty output and patient-only processing cost\n")
    print(f'|Arm|Patient / {len(patient)}|Under 1 s / {len(short)}|5 s or longer / {len(long)}|'
          f'Other / {len(other)}|p50 / p95 ms|Active RTF|CPU s|CPU %|')
    print("|---|---|---|---|---|---|---|---|---|")
    for m in "ABCDEP":
        times = [r[m] for r in patient]
        work, cpu, wall = [sum(t[k] for t in times) for k in ("work", "cpu", "wall")]
        print(f'|{m}|{count(patient,m)}|{count(short,m)}|{count(long,m)}|'
              f'{count(other,m) if m != "P" else "—"}|{pct([t["delay"] for t in times])}|'
              f'{work/duration:.3f}|{cpu:.2f}|{100*cpu/wall:.1f}|')
    print("\nPatient rows by duration in A/B/C/D/E/P order.\n")
    for lo,hi in [(0,300),(300,500),(500,1000),(1000,2000),(2000,5000),(5000,31000)]:
        subset = [r for r in patient if lo*16 <= r["n"] < hi*16]
        print(f'- [{lo}, {hi}) ms, n={len(subset)},', "/".join(str(count(subset,m)) for m in "ABCDEP"))
    for m in "BP":
        first,last,n = [sum(r[m][k] for r in patient) for k in ("start","end","samples")]
        print(f'\n{m} spans include first sample on {first} clips and last on {last}. '
              f'They cover {100*n/(duration*16000):.1f}% of input samples.')
    for a,b in [("C","E"),("C","A"),("D","C"),("P","B")]:
        up = sum(bool(r[a]["provisional"]) and not r[b]["provisional"] for r in patient)
        down = sum(bool(r[b]["provisional"]) and not r[a]["provisional"] for r in patient)
        print(f'\n{a} versus {b} gained {up} nonempty outputs and lost {down}.')
    for name,sub in (("Patient", patient), ("Other", other)):
        held = sum(bool(r["C"]["provisional"]) and not r["E"]["provisional"] for r in sub)
        rescue = sum(bool(r["A"]["provisional"]) and not r["C"]["provisional"] for r in sub)
        print(f'\n{name} rows with C text but empty E, {held}. Raw A available when C empty, {rescue}.')
    print("\n## Endpoint diagnostics\n")
    print("600 ms fixed silence opportunities on offline B spans,",
          sum(r["B"]["silence600"] for r in patient))
    for m in "RCE":
        events = Counter()
        for r in patient:
            events.update(r[m]["events"])
        waits = [w for r in patient for w in r[m]["waits"]]
        print(f'\n{m} produced {events["pause"]} pause turns and {events["stop"]} forced stop turns. '
              f'Smart Turn ran {sum(r[m]["smart"] for r in patient)} times. '
              f'Pause policy wait p50 / p95 ms {pct(waits)}.')
        if m == "E":
            for reason in ("insufficient_voice_evidence", "reference_required", "overlap",
                           "other_speaker", "verification_pending", "no_transcript", "unverified_speaker"):
                if events[reason]:
                    print(f'\n- {reason} × {events[reason]}')
    print("\nOther-speaker guarded turn events\n")
    others = Counter()
    for r in other:
        others.update(r["E"]["events"])
    for reason in ("insufficient_voice_evidence", "reference_required", "overlap", "other_speaker",
                   "verification_pending", "no_transcript", "unverified_speaker", "pause", "stop"):
        if others[reason]:
            print(f'- {reason} × {others[reason]}')
    print("\n## Synthetic conditions\n")
    print("|Stress|Trials|A|B|C|D|E|C / D exact nonempty matches to own clean text|")
    print("|---|---|---|---|---|---|---|---|")
    clean = {r["key"]:r for r in patient}
    for kind in ("quiet", "fan", "ac", "traffic", "channel", "speech", "echo_proxy"):
        sub = [r for r in rows if r["kind"] == kind]
        def matches(m):
            return sum(bool(r[m]["provisional"]) and
                       r[m]["provisional"] == clean[r["key"]][m]["provisional"] for r in sub)
        availability = "|".join(str(count(sub,m)) for m in "ABCDE")
        print(f'|{kind}|{len(sub)}|{availability}|{matches("C")} / {matches("D")}|')
    print("\nSee [protocol and limitations](phase4a.md). Counts indicate availability only.")


if __name__ == "__main__":
    table(json.loads(Path(".local-demo/phase4a/private.json").read_text("utf8")))
