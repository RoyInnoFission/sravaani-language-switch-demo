"""Paced local development-only replay. Only aggregate counts and timings leave RAM."""
import argparse
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from benchmarks.phase1b import (ReviewStream, confirmed, controls_for_review, development,
                                enrollment, load, probe, read_clip)
from benchmarks.phase1b_review import LOCAL
from playback.speech_check import CallerIdentity, SpeechChecks, SpeakerGuard, interference_reason
from playback.telephone_verifier import load_verifier
from playback.turn_routing import TurnModel
from playback.verification_shadow import BUDGETS, Draft, Provisional, ShadowGuard


class Stream(ReviewStream):
    def before_verification(self,pcm,regions,eos):
        self.speaker_guard.close_probe(self.turn_id,pcm,regions,self.base,eos,self.draft)


def identity(v, refs=()):
    result = CallerIdentity(isolate_caller=False,verifier=v)
    if refs:
        a,b = refs
        if not trusted(a,b,v):
            raise ValueError("Untrusted pair")
        result.reference,result.confirmation = a.vector,b.vector
        result.confirmed_banks = ((a.vector,),(b.vector,))
        result.agreement = float(a.vector.original @ b.vector.original)
    return result


def trusted(a,b,v):
    return bool(a and b and a.key != b.key and a.key.split("-")[0]==b.key.split("-")[0]
                and min(a.length,b.length)>=10400 and a.clean and b.clean
                and enrollment(a,b,v)["consistent"])


def verify_held(checks,v,pair,pcm,n):
    # A private rescore with a fresh, fixed identity. No enrollment or assistant output.
    if interference_reason(np.frombuffer(pcm,"<i2")):
        return False
    guard = SpeakerGuard(checks,identity(v,pair),require_match=True)
    vector,ov,voice,confidence,isolated,activity = checks.inspect_guard(pcm)
    guard.turn = 1
    guard.status = "checked"
    guard.evidence = [(vector,ov,voice,n,confidence,isolated)]
    if activity is not None:
        guard.activity = [(vector,0,activity)]
    if guard.interference(np.frombuffer(pcm,"<i2")):
        return False
    decision = guard.decision(1,has_transcript=False)
    return decision["accepted"] and decision["voice_match"]


def replay(model,checks,caller,budget,x,buffer=None,clip=0):
    guard = ShadowGuard(checks,caller,budget)
    stream = Stream(model,speaker_guard=guard,browser_preview=True,endpoint_context="faq")
    start = time.perf_counter()
    counts = Counter(clips=1,short=int(len(x)<16000))
    accepted = False
    for i in range(0,len(x)+2560,2560):
        packet = x[i:i+2560].tobytes()
        time.sleep(max(0,start+min(i+2560,len(x))/16000-time.perf_counter()))
        result = stream.feed(packet,final=not packet)
        for t in result["turns"]:
            accepted |= bool(t["transcript"].strip() and t["speaker"]["voice_match"])
            counts["kept_turns"] += 1
            guard.inputs.pop(t["id"],None)
        for t in result["rejected_turns"]:
            status = t["speaker"]["status"]
            counts["hold_"+status] += 1
            held = guard.inputs.pop(t["id"],None)
            if buffer and held and status in ("reference_required","insufficient_voice_evidence",
                                               "verification_pending"):
                counts["buffered"] += int(buffer.hold(Draft(buffer.owner,clip,*held)))
    elapsed = time.perf_counter()-start
    counts.update(guard.stats)
    counts["turns"] = len(guard.outcomes)
    counts["completed"] = sum(s=="complete" for s in guard.outcomes.values())
    counts["complete_clips"] = int("complete" in guard.outcomes.values())
    counts["decided_clips"] = int(bool(guard.outcomes))
    counts["pending_at_decision"] = sum(s=="pending" for s in guard.outcomes.values())
    counts["accepted"] = int(accepted)
    counts["accepted_short"] = int(accepted and len(x)<16000)
    # Wall delay after the final scheduled sample. Also retain start-to-finish time.
    return counts,(elapsed*1000-len(x)/16,elapsed*1000)


def summarize(rows,wall,cpu):
    counts = Counter()
    for c,_ in rows:
        counts.update(c)
    counts = dict(counts)
    if rows:
        p = np.percentile([t for _,t in rows],[50,95],axis=0).round(1)
        counts.update(finish_ms=p[:,0].tolist(),end_to_end_ms=p[:,1].tolist(),
                      cpu_pct=round(100*cpu/wall,1),seconds=round(wall,2))
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    timer = threading.Timer(740,lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    os.environ.update(SRAVAANI_HI_FINAL="precision",SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on",SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off")
    from voicebot_worker import warm_final_models
    groups = development(args.root)
    labels = load(groups)
    history = json.loads((LOCAL/"diagnostics.json").read_text())
    missed = {r["key"] for r in history["rows"] if any(
        "turn" in e and not e["probes"] for e in r["C"]["events"])}
    audio = {k:read_clip(p) for g in groups.values() for k,p in g.items()}
    if len(audio)!=46 or sum(map(len,audio.values()))!=1603840 or len(missed)!=23:
        raise ValueError("Development cohort mismatch")
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    checks.load_models()
    v = load_verifier(checks.directory)
    warm_final_models()
    refs = {}
    later = {}
    samples = {}
    positives = []
    negatives = []
    for call,group in groups.items():
        patients = confirmed(labels,group)
        for k in patients:
            x = audio[k]
            if len(x)>=16000:
                samples[k] = probe(checks,k,x,model.speech_regions(x))
        # Separate retrospective scenario: the last qualifying pair checks earlier holds.
        for a,b in combinations(patients,2):
            if trusted(samples.get(a),samples.get(b),v):
                later[call] = (samples[a],samples[b])
        # First qualifying chronological pair. No optimization against probe outcomes.
        for b in patients:
            for a in patients[:patients.index(b)]:
                if trusted(samples.get(a),samples.get(b),v):
                    refs[call] = (samples[a],samples[b])
                    positives.extend((refs[call],q) for q in patients if q not in (a,b))
                    break
            if call in refs:
                break
    for a,b,q in controls_for_review(labels):
        if trusted(samples.get(a),samples.get(b),v):
            negatives.append(((samples[a],samples[b]),q))
    if not positives or not negatives:
        raise ValueError("Reviewed trials required")
    report = {"reference_groups":len(refs),"reviewed":{},"natural":{}}
    target = LOCAL.parent/"phase2a"
    target.mkdir(exist_ok=True)

    def save():
        report["seconds"] = round(time.perf_counter()-started,2)
        (target/"summary.tmp").write_text(json.dumps(report,indent=2,allow_nan=False))
        (target/"summary.tmp").replace(target/"summary.json")
        print("Checkpoint",len(report["reviewed"]),len(report["natural"]),report["seconds"],flush=True)

    # Every arm sees the same reviewed positive and negative trials.
    for budget in (None,*BUDGETS):
        section = {}
        for name,trials in (("same",positives),("different",negatives)):
            rows = []
            wall,cpu = time.perf_counter(),time.process_time()
            for pair,k in trials:
                if k in {p.key for p in pair}:
                    raise ValueError("Self verification")
                rows.append(replay(model,checks,identity(v,pair),budget,audio[k]))
            section[name] = summarize(rows,time.perf_counter()-wall,time.process_time()-cpu)
        report["reviewed"][str(budget)] = section
        save()

    for budget in (None,500):
        wall,cpu = time.perf_counter(),time.process_time()
        rows,prior = [],[]
        total = Counter()
        for call,group in groups.items():
            caller = identity(v)
            owner = object()
            buf = Provisional(owner)
            pair = later.get(call)
            ids = [list(group).index(s.key) for s in pair] if pair else []
            for i,k in enumerate(group):
                row = replay(model,checks,caller,budget,audio[k],buf,i)
                rows.append(row)
                if k in missed:
                    prior.append(row)
                if labels["clips"].get(k,{}).get("label")=="patient":
                    total["patient_clips"] += 1
                    total["patient_text"] += row[0]["accepted"]
                    if len(audio[k])<16000:
                        total["short_patient"] += 1
                        total["short_patient_text"] += row[0]["accepted"]
                if ids and i==max(ids):
                    attempted,matched = buf.reconsider(owner,ids,
                        lambda pcm,n:verify_held(checks,v,pair,pcm,n))
                    total["reconsidered"] += attempted
                    total["shadow_matches"] += matched
            buf.clear()
            total["enrolled_calls"] += int(caller.reference is not None)
            print("Natural arm",budget,"calls",call,flush=True)
        stats = summarize(rows,time.perf_counter()-wall,time.process_time()-cpu)
        old = Counter()
        for c,_ in prior:
            old.update(c)
        report["natural"][str(budget)] = dict(**stats,**total,previous_missing=dict(old))
        save()
    checks.work.shutdown()
    timer.cancel()


if __name__ == "__main__":
    main()
