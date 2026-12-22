"""Opt-in Phase 7B experiments. G is the only turn policy. No action authority."""
from collections import Counter
import time
import unicodedata

import numpy as np

from playback.preservation_review import review_status
from playback.integrated import Integrated, clean, pcm, regions
from playback.ablation import tiles
from playback.endpoint_lab import CONTEXT
from playback.hybrid_endpoint import tokens
from playback.speech_check import MIN_BRIEF_PROBE

ARMS=("I0","I1","I2","I3","I4")
CUES={
    "phone":("ফোন","নম্বর","mobile","phone","number","नंबर"),
    "datetime":("তারিখ","কবে","কখন","সময়","কটা","date","time","when","कब"),
    "doctor":("ডাক্তার","চিকিৎসক","doctor","डॉक्टर"),
    "description":("সমস্যা","লক্ষণ","বিস্তারিত","symptom","describe","problem","तकलीफ"),
    "confirmation":("নিশ্চিত","ঠিক আছে","হ্যাঁ না","confirm","yes or no","सही"),
}


def context(mode,manual,question,state):
    """Resolve only prior dialogue information. Never examine the caller response."""
    if (mode not in ("manual","auto","unknown") or manual not in CONTEXT or
            state not in ("",*CONTEXT) or not isinstance(question,str) or len(question)>300):
        raise ValueError("Invalid reply context")
    if mode=="manual":
        return manual,"manual"
    if mode=="unknown":
        return "general","unknown"
    if state:
        return state,"dialogue slot"
    text=unicodedata.normalize("NFC",question.casefold())
    hits=[k for k,words in CUES.items() if any(unicodedata.normalize("NFC",w) in text for w in words)]
    if len(hits)==1:
        return hits[0],"preceding question"
    return "general","ambiguous" if hits else "open"


def consistent(enc,a,b):
    # A positive WeSpeaker check supplements existing dual enrollment criteria.
    return bool(enc.consistent(a,b) and float(a["wespeaker"]@b["wespeaker"])>=.20)


class Opening:
    """A simulated two-question exchange provides candidate roles, never identity."""
    def __init__(self,guided):
        self.guided=guided
        self.seen=0
        self.first=None
        self.reason="awaiting independent answers"
        self.ready=False

    def consider(self,bank,x,left):
        if self.ready or self.seen>=2:
            return
        self.seen+=1
        speech=bank.model.speech_regions(x)
        parts=[]
        for a,b,weak in tiles(speech):
            if weak or b-a<10400:
                continue
            result=bank.enc.inspect_guard(x[a:b].tobytes(),enrolling=True)
            if clean(result,b-a):
                parts.append((b-a,result[0]))
        if self.seen==2 and not self.first:
            self.reason="first reply failed · "+self.reason
            return
        if not parts or sum(n for n,_ in parts)<.45*sum(r["end"]-r["start"] for r in speech):
            self.reason="insufficient solo evidence"
            return
        v=max(parts,key=lambda p:p[0])[1]
        if any(not consistent(bank.enc,v,w) for _,w in parts if w is not v):
            self.reason="inconsistent opening tiles"
            return
        if self.seen==1:
            for r in speech:
                a=r["start"]
                if not r.get("tentative") and r["end"]-a>=48000:
                    y=x[a:a+48000]
                    check=bank.enc.inspect_guard(y.tobytes(),enrolling=True)
                    if clean(check,len(y)) and consistent(bank.enc,check[0],v):
                        self.first=(left,left+len(x),v,check[0],y.astype("f")/32768)
                        self.reason="candidate · need second reply"
                        return
            self.reason="no clean continuous 3 s"
            return
        start,end,prior,sample_voice,sample=self.first
        self.first=None
        if left<end or not all(consistent(bank.enc,w,v) for w in (prior,sample_voice)):
            self.reason="opening conflict"
            return
        if not self.guided:
            self.reason="consistent voice · role unknown"
            return
        bank.anchors=(prior,v)
        bank.anchor_ids=(start,left)
        bank.sample_id=start
        bank.sample=sample
        bank.until=left+len(x)
        self.ready=True
        self.reason="guided candidate · role unverified"


def residual(probes,active,empty,margin,agreement,voice):
    if empty:
        return "empty · review boundary"
    if not active:
        return "opening · unverified"
    confident=[p for p in probes if p.get("clean") and p.get("match") is not None]
    if confident and all(not p["match"] for p in confident) and len(confident)==len(probes):
        return "quarantine · consistent speaker conflict"
    if any(p.get("overlap") for p in probes):
        return "review · possible mixture"
    if not voice or (margin is not None and margin<1.5 and agreement is False):
        return "review · weak or inconsistent"
    if not confident or len(confident)!=len(probes) or not all(p["match"] for p in confident):
        return "review · incomplete identity"
    return "review · presence only"


def trim(rows,base,veto):
    """Only trim a confirmed trailing run. Keep earlier speech and all later resumptions."""
    if not rows or not veto:
        return rows
    start,stop=veto
    if not (rows[0]["start"]+base+12800<=start<rows[-1]["end"]+base<=stop):
        return rows
    return [dict(r,end=min(r["end"],start-base)) for r in rows if r["start"]+base<start]


class Protected(Integrated):
    def __init__(self,model,config):
        cfg=dict(config)
        exp=cfg.pop("protected",None)
        if not isinstance(exp,list) or len(exp)!=5:
            raise ValueError("Missing preservation options")
        arm,mode,question,state,guided=exp
        if (arm not in ARMS or type(guided)!=bool or not isinstance(cfg.get("integrated"),list)
                or len(cfg["integrated"])!=2 or cfg["integrated"][0]!="H3"
                or not isinstance(cfg.get("endpoint"),list) or len(cfg["endpoint"])!=2):
            raise ValueError("Invalid preservation arm")
        self.variant=arm
        self.kind,self.origin=context(mode,cfg["endpoint"][1],question,state)
        cfg["endpoint"]=["G",self.kind]
        self.auto=Opening(guided) if arm=="I3" and not cfg["integrated"][1] else None
        super().__init__(model,cfg)
        self.config["protected"]=[arm,mode,"",state,guided]
        self.review_counts=Counter()
        self.veto=None
        self.checked=None
        self.streak=0
        self.previous_support=False
        self.trims=set()
        self.drafts={}
        if arm!="I0":
            self.observe_drafts()
        if arm in ("I2","I3"):
            self.protect_tail()

    def observe_drafts(self):
        t=self.stream
        original=t.paused_candidates
        def candidates(x,rows,*,closing=False):
            result=original(x,rows,closing=closing)
            b=rows[-1]["end"]
            key=t.base+b
            evidence=t.endpoint_evidence(min(len(x),b+2000),b)
            draft=tokens(" ".join(r["text"] for r in t.pause_result[0]))
            if not closing or key not in self.drafts:
                self.drafts[key]=(draft,evidence)
            return result
        t.paused_candidates=candidates

    def protect_tail(self):
        t=self.stream
        original=t.pause_boundary
        def boundary(x,rows):
            selected=trim(rows,t.base,self.veto)
            if selected is not rows:
                self.trims.add(self.veto[0])
            return original(x,selected)
        t.pause_boundary=boundary

    def route7(self,data,final):
        super().route7(data,final)
        if self.variant not in ("I2","I3") or self.activation is None or not self.ev.anchors:
            return
        end=len(self.routed)//2
        # Observe successive 960 ms windows. No waveform replacement or lookahead.
        if self.checked is None:
            self.checked=end
        while self.checked+15360<=end:
            a=self.checked
            self.checked+=15360
            pair=[]
            for buf in (self.raw,self.extracted):
                x=pcm(buf,a,self.checked)
                if sum(r-l for l,r in regions(self.local,x,0))<9600:
                    break
                result=self.ev.enc.inspect_guard(x.tobytes())
                _,match=self.ev.enc.compare(self.ev.anchors,result[0],len(x))
                pair.append((clean(result,len(x)),match,result[1]))
            self.veto=None
            if len(pair)==2 and all(ok and not match for ok,match,_ in pair):
                self.streak+=1
                if self.previous_support and self.streak>=2:
                    self.veto=(self.checked-self.streak*15360,self.checked)
            else:
                self.streak=0
                self.previous_support=bool(len(pair)==2 and any(m or o>=.18 for _,m,o in pair))
        # Never extend a conflict past the last fully inspected sample.

    def review_card(self,c):
        super().review_card(c)
        if self.variant=="I0":
            return
        a,b=c["sample_start"],c["sample_end"]
        if self.auto and b>a and not (c.get("boundary") or {}).get("forced",True):
            self.auto.consider(self.ev,pcm(self.raw,a,b),a)
        active=self.activation is not None and b>self.activation
        x=pcm(self.raw,a,b)
        y=pcm(self.routed,a,b)
        draft,evidence=self.drafts.get((c.get("boundary") or {}).get("offset"),((),None))
        self.drafts={k:v for k,v in self.drafts.items() if k>b}
        margin=round(evidence[1],2) if evidence else None
        same=tokens(c["text"])==draft if draft else None
        spans=regions(self.local,y,a)
        gain=round(10*np.log10((1+np.sum(y.astype(float)**2))/(1+np.sum(x.astype(float)**2))),2)
        status=residual(c["speaker"]["probes"],active,not c["text"],margin,same,spans)
        fresh=None
        check=None
        if active and self.ev.anchors and status.startswith("quarantine"):
            # Require independent support on the emitted channel. A single
            # conflict, a weak tile or an empty draft never deletes a word.
            decisions=[]
            for p in c["speaker"]["probes"]:
                l,r=p["start"],p["end"]
                if l<self.activation or r-l<MIN_BRIEF_PROBE:
                    continue
                z=pcm(self.extracted,l,r)
                res=self.ev.enc.inspect_guard(z.tobytes())
                _,hit=self.ev.enc.compare(self.ev.anchors,res[0],len(z))
                if clean(res,len(z)):
                    decisions.append(hit)
            check=bool(decisions and not any(decisions) and len(decisions)==len(c["speaker"]["probes"]))
            if not check:
                status="review · conflicting evidence"
            elif b-a<=160000:
                fresh=tokens(self.extracted_read(max(a,self.activation),b))==tokens(c["text"])
        if not self.ev.anchors and status.startswith("quarantine"):
            status="review · no anchors"
        c["residual"]=dict(status=status,margin=margin,agreement=same,gain=float(gain),
                           reset_agreement=fresh,extracted_conflict=check,
                           activity=spans,voiced_ms=sum(r-l for l,r in spans)/16,
                           trims=sorted(p for p in self.trims if a<=p<b))
        status=review_status(self.variant,c["residual"])
        c["residual"]["status"]=status
        self.review_counts[status]+=1

    def feed(self,data,final=False):
        start=time.perf_counter()
        before=self.work7
        out=super().feed(data,final)
        info=out["integrated"]
        info.update(arm=self.variant,context=self.kind,origin=self.origin,
                    opening=self.auto.reason if self.auto else "confirmed intervals only",
                    eligible=sum(e["eligible"] for e in self.ev.audit),tiles=len(self.ev.audit),
                    anchor_count=len(self.ev.anchors),sample=self.ev.sample is not None,
                    trims=len(self.trims),flags=dict(self.review_counts))
        if self.auto and self.auto.ready:
            info["reference"]="two acoustic candidates · role unverified"
            out["stats"]["reference"]=info["reference"]
        if final:
            info["timings"]=self.profile.snapshot()
        self.work7=before+time.perf_counter()-start
        if final:
            self.drafts.clear()
        return out

    def discard_audio(self):
        super().discard_audio()
        self.auto=None
        self.drafts.clear()
