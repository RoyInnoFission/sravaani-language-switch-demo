"""Local diagnosis. No transcript, voiceprint, source path or audio in the report."""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time

import numpy as np

from benchmarks.phase01 import read_clip
from benchmarks.phase1b_review import LOCAL, confirmed, development, load
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks, RATE
from playback.telephone_verifier import load_verifier
from playback.turn_routing import TurnModel, TurnStream
from playback.voice_fusion import VoicePrint

BANDS = ("<300","300-499","500-999","1000-2000",">2000")


def band(n):
    return BANDS[sum(n >= bound for bound in (4800,8000,16000,32001))]


@dataclass(eq=False)
class Sample:
    key: str
    vector: VoicePrint
    length: int
    clean: bool


def similarity(x,y):
    return dict(ecapa=float(x.original @ y.original),
                ecapa_centered=float(x.joint[:192] @ y.joint[:192])/.4,
                wespeaker_centered=float(x.joint[192:] @ y.joint[192:])/.6,
                joint=float(x.joint @ y.joint))


def enrollment(a,b,v):
    out = similarity(a.vector,b.vector)
    out["fusion"] = v.enrollment_score(a.vector,b.vector)
    out["consistent"] = bool(out["ecapa"] >= .20 and out["fusion"] >= v.enrollment_min)
    return out


def scores(pair, vector, n, v):
    result = [similarity(a.vector,vector) for a in pair]
    if len(pair) != 2:
        return dict(anchors=result)
    left,right = (a.vector for a in pair)
    value = v.score(left,right,vector,n)
    limit = v.brief_min if n < 24000 else v.normal_min
    return dict(anchors=result, fusion=value, limit=float(limit), passes=bool(value>=limit),
                duration_supported=n>=7040)


def probe(checks,key,x,regions):
    # One contiguous window. Count VAD support without joining disjoint runs.
    if not regions:
        return None
    def window(r):
        stop = r["end"]
        start = max(regions[0]["start"], stop-3*RATE)
        n = sum(max(0,min(stop,t["end"])-max(start,t["start"])) for t in regions)
        return n,start,stop
    n,a,b = max(map(window,regions))
    if n < 1024:
        return None
    vector,ov,voice,pair,isolated,_ = checks.inspect_guard(x[a:b].tobytes(),enrolling=True)
    clean = (ov is not None and pair is not None and ov < .18 and pair < .08 and
             voice is not None and voice >= .45 and not isolated and
             any(not r.get("tentative") and r["start"]<b and r["end"]>a for r in regions))
    return Sample(key,vector,n,bool(clean))


def pool(items):
    # Duration-weighted, independently normalized model means. Never splice PCM.
    def mean(attr,section,scale=1.):
        z = sum(getattr(s.vector,attr)[section]*s.length for s in items)
        return z*(scale/max(np.linalg.norm(z),1e-8))
    raw = mean("original",slice(None))
    joint = np.r_[mean("joint",slice(192),np.sqrt(.4)),mean("joint",slice(192,None),np.sqrt(.6))]
    return Sample("+".join(s.key for s in items),VoicePrint(raw,joint,True),
                  sum(s.length for s in items),True)


class Progressive:
    def __init__(self, verifier):
        self.v = verifier
        self.bank = []
        self.short = []
        self.refs = ()
        self.trials = []

    def update(self,p):
        if self.refs or p is None or not p.clean or p.length < 7040:
            return
        if p.length < 10400:
            self.short.append(p)
            if sum(a.length for a in self.short) < 10400:
                return
            p = pool(self.short)
            self.short = []
        for earlier in self.bank:
            result = enrollment(earlier,p,self.v)
            self.trials.append(dict(left=earlier.key,right=p.key,**result))
            if result["consistent"]:
                self.refs = (earlier,p)
                return
        self.bank.append(p)


class DiagnosticIdentity(CallerIdentity):
    def __init__(self,v,automatic=False,refs=()):
        super().__init__(isolate_caller=False,verifier=v)
        self.automatic = automatic
        self.seen = {r.vector:r for r in refs}
        self.events = []
        if refs:
            self.reference,self.confirmation = (s.vector for s in refs)
            self.agreement = float(self.reference.original @ self.confirmation.original)
            self.confirmed_banks = ((self.reference,),(self.confirmation,))

    def anchors(self):
        if self.reference is None:
            return (self.seen[self.provisional],) if self.provisional is not None else ()
        return (self.seen[self.reference],self.seen[self.confirmation])

    def state(self):
        return ("ready" if self.reference is not None else
                "partial" if self.provisional is not None else "empty")

    def decide(self,evidence,status,**kwargs):
        before = self.anchors()
        rec = dict(before=self.state(),worker=status,probes=[],
                   reference_ms=sum(r.length for r in before)/16,
                   candidate=bool(kwargs["enroll"]))
        for vector,ov,voice,n,*extra in evidence:
            if not isinstance(vector,VoicePrint):
                continue
            p = Sample(self.key,vector,n,False)
            self.seen[vector] = p
            row = dict(ms=n/16,overlap=ov,voice=voice)
            if before:
                row.update(scores(before,vector,n,self.verifier))
                if len(before)==1:
                    row["enrollment"] = enrollment(before[0],p,self.verifier)
            rec["probes"].append(row)
        if not self.automatic:
            kwargs["enroll"] = False
        out = super().decide(evidence,status,**kwargs)
        rec.update(after=self.state(),pre_strict=out["status"],pre_accepted=out["accepted"])
        self.events.append(rec)
        return out


class ReviewStream(TurnStream):
    """Keep at most one draft in this offline stream, separate from accepted results."""
    draft = ""

    def select(self,rows):
        selected,decision = super().select(rows)
        self.draft = " ".join(r["text"] for r in selected).strip()
        return selected,decision


class ReviewGuard(SpeakerGuard):
    def decision(self,turn,**kwargs):
        draft = self.stream.draft
        out = super().decision(turn,**kwargs)
        row = self.identity.events[-1]
        row.update(turn=turn,draft=bool(draft),strict=out["status"])
        self.drafts[turn] = draft
        return out


def run(model,checks,identity,key,x):
    identity.key = key
    identity.events = []
    guard = ReviewGuard(checks,identity,require_match=True)
    stream = ReviewStream(model,speaker_guard=guard,browser_preview=True,endpoint_context="faq")
    guard.stream = stream
    guard.drafts = {}
    start = time.perf_counter()
    reasons = Counter()
    held = deque(maxlen=3)
    committed = False
    state = identity.state()
    try:
        for i in range(0,len(x)+2560,2560):
            data = x[i:i+2560].tobytes()
            time.sleep(max(0,start+min(i+2560,len(x))/RATE-time.perf_counter()))
            result = stream.feed(data,final=not data)
            for t in result["turns"]:
                committed |= bool(t["transcript"].strip())
                guard.drafts.pop(t["id"],None)
            for t in result["rejected_turns"]:
                reasons[t["speaker"]["status"]] += 1
                text = guard.drafts.pop(t["id"],"")
                if text:
                    held.append(text)
        return dict(start=state,end=identity.state(),text=committed,held_draft=bool(held),
                    reasons=dict(reasons),events=identity.events,
                    final_ms=round((time.perf_counter()-start-len(x)/RATE)*1000,1))
    finally:
        held.clear()
        guard.drafts.clear()
        guard.stream = None
        stream.draft = ""


def seed(keys,probes):
    choices = [probes[k] for k in keys if probes[k] and probes[k].length>=10400]
    return tuple(choices[:2]) if len(choices)>=2 else ()


def controls_for_review(labels):
    for trial,label in labels["comparisons"].items():
        if label != "different":
            continue
        a,b,q = trial.split("|")
        if a==b or a[:3]!=b[:3] or a[:3]==q[:3]:
            raise ValueError("Control grouping")
        if all(labels["clips"][k]["label"]=="patient" for k in (a,b,q)):
            yield a,b,q


def experiment(root):
    from voicebot_worker import warm_final_models
    os.environ.update(SRAVAANI_HI_FINAL="precision",SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on",SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off")
    groups = development(root)
    labels = load(groups)
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    checks.load_models()
    v = load_verifier(checks.directory)
    warm_final_models()
    rows = []
    trials = {}
    controls = []
    for call,group in groups.items():
        audio = {k:read_clip(p) for k,p in group.items()}
        vad = {k:model.speech_regions(x) for k,x in audio.items()}
        probes = {k:probe(checks,k,x,vad[k]) for k,x in audio.items()}
        # Deliberate lookahead only for D*. No access to this pair in C/E.
        long = [k for k,x in audio.items() if len(x)>=RATE]
        proxy = seed(sorted(long,key=lambda k:-len(audio[k])),probes)
        known = confirmed(labels,group)
        oracle = seed([k for k in long if k in known],probes)
        auto = DiagnosticIdentity(v,automatic=True)
        learner = Progressive(v)
        trials[call] = dict(progressive=learner.trials)
        for name,pair in (("proxy",proxy),("oracle",oracle)):
            if pair:
                trials[call][name] = dict(keys=[s.key for s in pair],**enrollment(*pair,v))
        for key,x in audio.items():
            spans = vad[key]
            row = dict(key=key,ms=len(x)/16,band=band(len(x)),
                       voiced_ms=sum(r["end"]-r["start"] for r in spans)/16,
                       A=bool(model.asr.transcribe(x.tobytes(),"mixed").strip()),
                       B=any([bool(model.asr.transcribe(x[r["start"]:r["end"]].tobytes(),"mixed").strip())
                              for r in spans]))
            p = probes[key]
            row["sample"] = dict(ms=p.length/16,clean=p.clean) if p else None
            row["C"] = run(model,checks,auto,key,x)
            row["E"] = run(model,checks,DiagnosticIdentity(v,refs=learner.refs),key,x)
            prior = learner.refs or (learner.bank+learner.short)
            row["prior_ms"] = sum(a.length for a in prior)/16
            for mode,pair in (("proxy",proxy),("D",oracle)):
                if not pair or key in {s.key for s in pair} or (mode=="D" and key not in known):
                    continue
                row[mode] = run(model,checks,DiagnosticIdentity(v,refs=pair),key,x)
                row[mode]["lookahead"] = any(s.key>key for s in pair)
                if p:
                    row[mode]["offline"] = scores(pair,p.vector,p.length,v)
            learner.update(p)
            row["learned"] = [s.key for s in learner.refs]
            rows.append(row)
        print("Development calls completed",call,flush=True)
    for a,b,q in controls_for_review(labels):
        keys = [a,b,q]
        lookup = {k:p for g in groups.values() for k,p in g.items()}
        samples = {k:read_clip(lookup[k]) for k in keys}
        refs = seed([a,b],{k:probe(checks,k,samples[k],model.speech_regions(samples[k])) for k in (a,b)})
        if refs:
            controls.append(run(model,checks,DiagnosticIdentity(v,refs=refs),q,samples[q]))
    return dict(rows=rows,trials=trials,controls=controls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    timer = threading.Timer(875,lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    LOCAL.mkdir(parents=True,exist_ok=True)
    report = experiment(args.root)
    report["seconds"] = round(time.perf_counter()-started,2)
    pending = LOCAL/"diagnostics.tmp"
    pending.write_text(json.dumps(report,default=lambda v:v.item(),indent=2,allow_nan=False))
    pending.replace(LOCAL/"diagnostics.json")
    print("Completed",len(report["rows"]),"clips in",report["seconds"],"seconds")
    timer.cancel()


if __name__ == "__main__":
    main()
