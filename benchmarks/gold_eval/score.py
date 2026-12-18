"""Score saved predictions against frozen independent corpus references."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from acquire import DATA
from prepare import norm
from rapidfuzz.distance import Levenshtein


def edits(reference, hypothesis):
    """Unit-cost Levenshtein; edit-operation ties use RapidFuzz's alignment."""
    counts = Counter(op.tag for op in Levenshtein.editops(reference,hypothesis))
    return dict(substitutions=counts["replace"],deletions=counts["delete"],insertions=counts["insert"],
                reference_units=len(reference))


def reference_edits(reference, hypothesis):
    """Small independent dynamic-programming implementation for scorer checks."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, a in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, b in enumerate(hypothesis, 1):
            cost, s, d, ins = previous[j - 1]
            diagonal = (cost + (a != b), s + (a != b), d, ins)
            cost, s, d, ins = previous[j]
            deletion = (cost + 1, s, d + 1, ins)
            cost, s, d, ins = current[j - 1]
            insertion = (cost + 1, s, d, ins + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda x: x[0]))
        previous = current
    _, s, d, ins = previous[-1]
    return dict(substitutions=int(s), deletions=int(d), insertions=int(ins), reference_units=len(reference))


def error_rates(pairs):
    words = Counter()
    chars = Counter()
    exact = 0
    for reference, hypothesis in pairs:
        r, h = norm(reference), norm(hypothesis)
        words.update(edits(r.split(), h.split()))
        chars.update(edits(r.replace(" ", ""), h.replace(" ", "")))
        exact += r == h
    def rate(c):
        return round(100 * (c["substitutions"] + c["deletions"] + c["insertions"]) / c["reference_units"], 2) if c["reference_units"] else None
    return dict(cases=len(pairs), exact_match=exact, words=dict(words), wer_pct=rate(words),
                characters=dict(chars), cer_pct=rate(chars))


def hypothesis(result):
    return " ".join(t["transcript"] for t in result.get("turns", []))


def fraction(k, n):
    return dict(numerator=k, denominator=n, pct=round(100*k/n, 2) if n else None)


def stats(values):
    values = sorted(values)
    if not values:
        return dict(n=0)
    return dict(n=len(values), median=round(statistics.median(values), 3),
                p95=round(values[max(0, __import__("math").ceil(.95*len(values))-1)], 3),
                minimum=round(values[0], 3), maximum=round(values[-1], 3))


def mucs_recipe(pairs, lang):
    """Reproduce the archive recipe's token mappings, without executing archive code."""
    base = DATA / "slr104/extracted/subtask2_blindtest_wReadme/inference"
    def mapping(name):
        result = {}
        for line in (base/name).read_text("utf8").splitlines():
            parts = line.split()
            if parts:
                result.setdefault(parts[0]," ".join(parts[1:]))
        return result
    punct = mapping("punct.mapping.txt")
    words = mapping("ben2engwords.txt" if lang == "bn" else "hin2engwords.txt")
    counts = {"normal":Counter(), "transliterated":Counter()}
    for ref,hyp in pairs:
        ref = ref.lower().split()
        hyp = " ".join(punct.get(w,w) for w in hyp.lower().split()).split()
        counts["normal"].update(edits(ref,hyp))
        hyp = " ".join(words.get(w,w) for w in hyp).split()
        counts["transliterated"].update(edits(ref,hyp))
    return {name:dict(**dict(c),wer_pct=round(100*(c['substitutions']+c['deletions']+c['insertions'])/c['reference_units'],2))
            for name,c in counts.items()}


def endpoint(case, result):
    turns = sorted(result.get("turns", []) + result.get("rejected_turns", []), key=lambda t:t.get("endpoint_s", 0))
    end = case.get("gold_speech_end_s")
    good = bool(end is not None and len(turns) == 1 and turns[0].get("endpoint_s") is not None
                and -.2 <= turns[0]["endpoint_s"] - end <= 1.85)
    return good, good and len(result.get("turns", [])) == 1


def main():
    manifests = [json.loads((DATA / "cases-notsofar.json").read_text("utf8"))]
    if (DATA / "cases-slr104.json").exists():
        manifests.append(json.loads((DATA / "cases-slr104.json").read_text("utf8")))
    cases = {c["id"]:c for m in manifests for c in m["cases"]}
    report = dict(runtime=json.loads((DATA / "runtime-freeze.json").read_text("utf8")),
                  meeting_metadata=manifests[0]["meeting_metadata"],
                  note="Fresh to the audited local records; upstream pretraining exposure is unknown. EOT metrics are annotation proxies.",
                  arms={})
    for directory in sorted((DATA / "results").iterdir()):
        if not directory.is_dir():
            continue
        loaded = [json.loads(p.read_text("utf8")) for p in sorted(directory.glob("*.json"))]
        pairs = [(cases[r["case_id"]], r) for r in loaded]
        assert all(c["pcm_sha256"] == r["case_pcm_sha256"] for c,r in pairs)
        arm = dict(completed_cases=len(pairs), errors=[r["case_id"] for c,r in pairs if r.get("error")],
                   processing_s=round(sum(r.get("processing_s",0) for c,r in pairs),3),
                   source_s=round(sum(c["seconds"] for c,r in pairs),3),
                   elapsed_s=round(sum(r.get("elapsed_s",0) for c,r in pairs),3),
                   accepted_turns=sum(len(r["turns"]) for c,r in pairs),
                   held_turns=sum(len(r["rejected_turns"]) for c,r in pairs), recognition={})
        expected = {"direct":{c["id"] for c in manifests[0]["cases"] if c["task"]!="caller"},
                    "caller":{c["id"] for c in manifests[0]["cases"] if c["task"]=="caller"},
                    "isolation":{c["id"] for c in manifests[0]["cases"] if c["task"]=="caller"},
                    "multilingual":{c["id"] for c in cases.values() if c["id"].startswith("slr104-")},
                    "latency":{next(c["id"] for c in manifests[0]["cases"] if c["task"]=="recognition" and c["group"]==mid)
                               for mid in dict.fromkeys(c["group"] for c in manifests[0]["cases"] if c["task"]=="recognition")}}
        arm["expected_cases"] = len(expected[directory.name])
        arm["missing_cases"] = sorted(expected[directory.name]-{c["id"] for c,r in pairs})
        arm["processing_rtf_without_tail"] = round(arm["processing_s"]/arm["source_s"], 3) if arm["source_s"] else None
        groups = defaultdict(list)
        for c,r in pairs:
            if c["task"] not in ("noise_only", "caller"):
                key = f"{c['task']}/{c['language']}"
                groups[key].append((c["reference"], hypothesis(r)))
                if c["task"] in ("recognition", "conversation") and c["group"].startswith("MTG_"):
                    groups[key + "/" + c["group"]].append((c["reference"], hypothesis(r)))
                if c["task"] == "noise_mix":
                    groups[key + f"/{c['kind']}/{c['snr_db']}dB"].append((c["reference"], hypothesis(r)))
        arm["recognition"] = {key:error_rates(p) for key,p in groups.items()}
        arm["final_language_distribution"]={lang:dict(Counter(t.get("language","unknown") for c,r in pairs if c["language"]==lang for t in r["turns"]))
                                           for lang in sorted({c["language"] for c,r in pairs})}
        arm["final_decoders"]=dict(Counter(d for c,r in pairs for t in r["turns"] for d in t.get("decoders",[])))
        arm["isolation_states"]=dict(Counter(r.get("isolation_status","unknown") for c,r in pairs))
        arm["nemo_context_term_turns"]=sum(bool(t.get("context_terms")) for c,r in pairs for t in r["turns"])
        if directory.name == "multilingual":
            arm["mucs_publisher_recipe"] = {lang:mucs_recipe([(c["reference"],hypothesis(r)) for c,r in pairs if c["language"]==lang],lang)
                                            for lang in ("bn","hi") if any(c["language"]==lang for c,r in pairs)}
        solos = [(c,r) for c,r in pairs if c["task"] == "recognition" and c.get("gold_speech_end_s") is not None]
        arm["endpoint_proxy"] = fraction(sum(endpoint(c,r)[0] for c,r in solos),len(solos))
        arm["usable_endpoint_proxy"] = fraction(sum(endpoint(c,r)[1] for c,r in solos),len(solos))
        pauses = [(c,r) for c,r in pairs if c["task"] == "pause"]
        for origin in sorted({c["pause_origin"] for c,r in pauses}):
            panel = [(c,r) for c,r in pauses if c["pause_origin"] == origin]
            preserved = sum(not any(t.get("endpoint_s",float("inf")) < gap[1]
                                   for gap in c["protected_gaps"] for t in r["turns"]+r["rejected_turns"])
                            and bool(r["turns"]) for c,r in panel)
            arm.setdefault("pause_proxy",{})[origin] = fraction(preserved,len(panel))
        for mode in ("all", "post_enrollment"):
            probes = [(c,r) for c,r in pairs if c["task"] == "caller" and
                      (mode == "all" or r["reference_ready_before"])]
            caller = {}
            for kind in sorted({c["kind"] for c,r in probes}):
                panel = [(c,r) for c,r in probes if c["kind"] == kind]
                caller[kind] = dict(acceptance=fraction(sum(bool(r["turns"]) for c,r in panel),len(panel)),
                                    fully_accepted=fraction(sum(bool(r["turns"]) and not r["rejected_turns"] for c,r in panel),len(panel)),
                                    recognition=error_rates([(c["reference"],hypothesis(r)) for c,r in panel]),
                                    statuses=dict(Counter(t.get("speaker",{}).get("status","missing")
                                                         for c,r in panel for t in r["turns"]+r["rejected_turns"])))
            arm["caller_"+mode] = caller
        sessions = defaultdict(list)
        for c,r in pairs:
            if c["task"] == "caller" and c["kind"] == "enroll":
                sessions[c["caller_session"]].append(r)
        arm["enrollment_ready_after_two"] = fraction(sum(len(rows)>=2 and rows[-1]["reference_ready_after"]
                                                         for rows in sessions.values()),len(sessions))
        noise = [(c,r) for c,r in pairs if c["task"] == "noise_only" or
                 (c["task"]=="caller" and c["kind"]=="noise_only")]
        arm["noise_only_final_trigger"] = fraction(sum(bool(r["turns"]) for c,r in noise),len(noise))
        arm["noise_only_draft_trigger"] = fraction(sum(bool(r["previews"]) or any(e["event"] == "transcription" and
                                                   norm(e["payload"].get("text","")) for e in r["events"]) for c,r in noise),len(noise))
        paced = [(c,r) for c,r in pairs if r["paced"] and c.get("gold_speech_end_s") is not None]
        arm["paced_final_after_gold_end_s"] = stats([t["emitted_wall_s"]-c["gold_speech_end_s"]
                                                     for c,r in paced for t in r["turns"] if t.get("endpoint_s",0)>=c["gold_speech_end_s"]-.2])
        arm["paced_first_preview_wall_s"] = stats([r["previews"][0]["wall_s"] for c,r in paced if r["previews"]])
        events = [e for c,r in pairs for e in r["events"]]
        contract_failures=[]
        for c,r in pairs:
            for event in r["events"]:
                p=event["payload"]
                issues=[]
                if p.get("schema_version")!=1 or not isinstance(p.get("stream_id"),str):
                    issues.append("version or stream ID")
                if event["event"]=="transcription":
                    if not isinstance(p.get("text"),str) or not isinstance(p.get("final"),bool) or not isinstance(p.get("turn_id"),int):
                        issues.append("transcription fields")
                elif event["event"]=="asr_metadata" and p.get("scope")!="caller_route":
                    if not isinstance(p.get("accepted"),bool) or not isinstance(p.get("turn_id"),int) or p.get("end_of_turn",{}).get("clock")!="input_audio":
                        issues.append("metadata fields")
                try:
                    json.dumps(p,allow_nan=False)
                except (ValueError,TypeError):
                    issues.append("not strict JSON")
                if issues:
                    contract_failures.append(dict(case=c["id"],event_id=event["id"],issues=issues))
        arm["json"] = dict(events=len(events), schema_version_1=sum(e["payload"].get("schema_version")==1 for e in events),
                           transcription_finals=sum(e["event"]=="transcription" and e["payload"].get("final",False) for e in events),
                           metadata=sum(e["event"]=="asr_metadata" for e in events),
                           metadata_pending_at_close=sum(r.get("metadata_pending",0) for c,r in pairs),
                           basic_contract_failures=contract_failures)
        report["arms"][directory.name] = arm
    (DATA / "aggregate.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n","utf8")
    print(json.dumps({key:{k:v for k,v in arm.items() if k in ("completed_cases","errors","processing_s","source_s","recognition","caller_all","enrollment_ready_after_two","endpoint_proxy","noise_only_final_trigger","paced_final_after_gold_end_s")}
                      for key,arm in report["arms"].items()},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    assert edits(["a","b"],[]) == dict(substitutions=0,deletions=2,insertions=0,reference_units=2)
    assert edits(["a","b"],["a","c","d"]) == dict(substitutions=1,deletions=0,insertions=1,reference_units=2)
    assert error_rates([("a b", "")])["wer_pct"] == 100
    assert error_rates([("a", "a a a")])["wer_pct"] == 200
    from itertools import product
    for a in (list(x) for n in range(4) for x in product("ab",repeat=n)):
        for b in (list(x) for n in range(4) for x in product("ab",repeat=n)):
            left,right=edits(a,b),reference_edits(a,b)
            assert sum(left[k] for k in ("substitutions","deletions","insertions"))==sum(right[k] for k in ("substitutions","deletions","insertions"))
    main()
