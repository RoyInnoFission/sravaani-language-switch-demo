"""Aggregate only. Never emit per-clip keys, words, timestamps, scores or profiles."""
from collections import Counter
import json
from statistics import median

from benchmarks.phase1b_review import LOCAL

BANDS = ("<300","300-499","500-999","1000-2000",">2000")


def summary(data):
    rows = data["rows"]
    counts = Counter()
    for row in rows:
        counts.update(row["reasons"])
    events = [event for row in rows for event in row["events"]]
    probes = [p for event in events for p in event["probes"]]
    scored = [p for p in probes if "passes" in p]
    evidence = [p["enrollment"] for p in probes if "enrollment" in p]
    return dict(clips=len(rows),text=sum(r["text"] for r in rows),
                draft_held=sum(r["held_draft"] for r in rows),
                draft_only=sum(r["held_draft"] and not r["text"] for r in rows),
                start_ready=sum(r["start"]=="ready" for r in rows),
                ended_ready=sum(r["end"]=="ready" for r in rows),
                turns=len(events),no_turn=sum(not r["events"] for r in rows),
                pre_strict_accepted=sum(e["pre_accepted"] for e in events),
                strict_reversals=sum(e["pre_accepted"] and e["strict"] not in
                                     ("caller_match","reference_ready") for e in events),
                turns_no_full_probe=sum(not e["probes"] for e in events),
                rejection_counts=dict(counts),completed_probes=len(probes),
                scored=len(scored),passes=sum(p["passes"] for p in scored),
                enrollment_comparisons=len(evidence),
                enrollment_agree=sum(p["consistent"] for p in evidence),
                median_finish_ms=median(r["final_ms"] for r in rows) if rows else None)


def score_summary(scores):
    values = {}
    for name in ["ecapa","wespeaker_centered","joint"]:
        if scores:
            values[name] = round(median(sum(a[name] for a in p["anchors"])/2 for p in scores),4)
    if scores:
        values["fusion"] = round(median(p["fusion"] for p in scores),4)
    return dict(n=len(scores),passes=sum(p["passes"] for p in scores),medians=values)


def describe_losses(rows,mode):
    counts = Counter()
    stages = Counter()
    for r in rows:
        if mode not in r:
            continue
        arm = r[mode]
        events = arm["events"]
        voiced = r["voiced_ms"]
        if arm["text"]:
            reason = "text"
        elif not events:
            reason = "no_guard_decision"
        elif not any(e["probes"] for e in events):
            reason = "no_full_probe"
        elif arm["end"]!="ready":
            reason = "enrollment_incomplete"
        elif not any(p.get("passes") for e in events for p in e["probes"]):
            reason = "ready_without_passing_preexisting_pair_score"
        else:
            reason = "passing_score_without_output"
        counts[reason]+=1
        if reason=="no_full_probe":
            stages["under440" if voiced<440 else "440_to_599" if voiced<600 else "600_or_more"]+=1
    return dict(clip_path=dict(counts),no_probe_by_offline_voiced_ms=dict(stages))


def aggregate(report):
    # suppress_preview also calls decide(), often many times per turn.
    # Only ReviewGuard.decision attaches a turn number and strict result.
    def finalized(arm):
        return {**arm,"events":[e for e in arm["events"] if "turn" in e]}
    rows = [{**r,**{mode:finalized(r[mode]) for mode in ("C","E","proxy","D") if mode in r}}
            for r in report["rows"]]
    trials = list(report["trials"].values())
    result = dict(seconds=report["seconds"],calls=len(trials),clips=len(rows),
                  voiced_ms=sum(r["voiced_ms"] for r in rows),
                  duration={},arms={},matched={},controls=summary(dict(rows=[finalized(r) for r in report["controls"]])))
    for band in BANDS:
        group = [r for r in rows if r["band"]==band]
        d = dict(n=len(group),vad=sum(r["voiced_ms"]>0 for r in group),
                 under440_voiced=sum(r["voiced_ms"]<440 for r in group),
                 A=sum(r["A"] for r in group), B=sum(r["B"] for r in group))
        for mode in ("C","E","proxy","D"):
            subset = [r[mode] for r in group if mode in r]
            d[mode] = dict(n=len(subset),text=sum(r["text"] for r in subset),
                          draft_only=sum(r["held_draft"] and not r["text"] for r in subset))
        result["duration"][band] = d
    for mode in ("C","E","proxy","D"):
        group = [r for r in rows if mode in r]
        result["arms"][mode] = summary(dict(rows=[r[mode] for r in group]))
        if mode in ("proxy","D"):
            result["matched"][mode] = dict(
                n=len(group),C=sum(r["C"]["text"] for r in group),
                E=sum(r["E"]["text"] for r in group),
                A=sum(r["A"] for r in group), B=sum(r["B"] for r in group),
                lookahead=sum(r[mode]["lookahead"] for r in group),
                future_free_text=sum(r[mode]["text"] and not r[mode]["lookahead"] for r in group),
                offline_supported=score_summary([r[mode]["offline"] for r in group
                    if r[mode].get("offline",{}).get("duration_supported")]),
                offline_under440=score_summary([r[mode]["offline"] for r in group
                    if "offline" in r[mode] and not r[mode]["offline"]["duration_supported"]]))
    by_call = [[r for r in rows if r["key"].split("-")[0]==prefix]
               for prefix in sorted({r["key"].split("-")[0] for r in rows})]
    pairs = [p for t in trials for p in t["progressive"]]
    res = dict(C_end=dict(Counter(g[-1]["C"]["end"] for g in by_call)),
               E_learned=sum(bool(g[-1]["learned"]) for g in by_call),
               E_usable=sum(any(r["E"]["start"]=="ready" for r in g) for g in by_call),
               E_pooled_refs=sum(any("+" in k for k in g[-1]["learned"]) for g in by_call),
               E_comparisons=len(pairs),E_agree=sum(p["consistent"] for p in pairs),
               E_ecapa_pass=sum(p["ecapa"]>=.2 for p in pairs),
               proxy_pairs=sum("proxy" in t for t in trials),
               proxy_agree=sum(t["proxy"]["consistent"] for t in trials if "proxy" in t))
    result["enrollment"] = res
    result["path"] = dict(
        A_without_B=sum(r["A"] and not r["B"] for r in rows),
        B_without_A=sum(r["B"] and not r["A"] for r in rows),
        A_without_vad=sum(r["A"] and not r["voiced_ms"] for r in rows),
        C_missing_by_start=dict(Counter(r["C"]["start"] for r in rows if not r["C"]["text"])),
        C_held_no_reference=sum(r["C"]["held_draft"] and r["C"]["end"]!="ready" for r in rows),
        C_held_under440_voiced=sum(r["C"]["held_draft"] and r["voiced_ms"]<440 for r in rows),
        C_missing_to_E_text=sum(not r["C"]["text"] and r["E"]["text"] for r in rows),
        C_text_to_E_missing=sum(r["C"]["text"] and not r["E"]["text"] for r in rows))
    result["losses"] = {mode:describe_losses(rows,mode) for mode in ("C","E","proxy")}
    result["enrollment"]["E_short_eligible"] = sum(bool(r["sample"] and r["sample"]["clean"]
        and 440<=r["sample"]["ms"]<650) for r in rows)
    result["enrollment"]["E_long_eligible"] = sum(bool(r["sample"] and r["sample"]["clean"]
        and r["sample"]["ms"]>=650) for r in rows)
    result["enrollment"]["E_pooled_trials"] = sum("+" in p["left"] or "+" in p["right"] for p in pairs)
    for mode in ("C","E","proxy","D"):
        events = [e for r in rows if mode in r for e in r[mode]["events"]]
        result["arms"][mode]["live_scores"] = score_summary(
            [p for e in events for p in e["probes"] if "passes" in p])
        result["arms"][mode]["pre_strict_reasons"] = dict(Counter(e["pre_strict"] for e in events))
    # The frozen verifier in phase01-models.json uses an enrollment limit of 1.21.
    # Use its actual float32 value when attributing enrollment failures.
    import numpy as np
    from pathlib import Path
    with np.load(Path("models/speech-selection/telephone_verifier.npz"),allow_pickle=False) as weights:
        limit,normal,brief = map(float,weights["limits"])
    result["limits"] = dict(enrollment=limit,normal=normal,brief=brief)
    def breakdown(comparisons):
        return dict(Counter("both_pass" if p["consistent"] else
                            "ecapa_only_fails" if p["fusion"]>=limit else
                            "fusion_only_fails" if p["ecapa"]>=.20 else "both_fail"
                            for p in comparisons))
    result["enrollment"]["E_filters"] = breakdown(pairs)
    result["enrollment"]["proxy_filters"] = breakdown([t["proxy"] for t in trials if "proxy" in t])
    result["enrollment"]["C_first_bank_scores"] = breakdown(
        [p["enrollment"] for r in rows for e in r["C"]["events"] for p in e["probes"]
         if "enrollment" in p])
    result["C_held_without_pair"] = sum(bool(r["C"]["held_draft"] and not r["C"]["text"]
        and r["C"]["end"]!="ready") for r in rows)
    draft_reasons = Counter()
    for r in rows:
        if r["C"]["held_draft"] and not r["C"]["text"]:
            draft_reasons.update(r["C"]["reasons"])
    result["C_draft_only_turn_reasons"] = dict(draft_reasons)
    result["matched"]["proxy"]["same_availability_as_C"] = sum(
        r["proxy"]["text"] == r["C"]["text"] for r in rows if "proxy" in r)
    return result


if __name__ == "__main__":
    print(json.dumps(aggregate(json.loads((LOCAL/"diagnostics.json").read_text())),indent=2))
