"""Phase 7A loopback experiment. No speaker decision here grants action authority."""
import base64
from collections import deque
import time

import numpy as np

from playback import live_lab as lab
from playback.ablation import Evidence, Isolation, Profile, instrument, tiles, RATE
from playback.endpoint_lab import Session
from playback.realtime import Trace
from playback.speech_check import covered_samples

ARMS=("H0","H1","H2","H3","H4")
TAGS={"caller","background","rejected","background_late"}
BLOCK=20480  # eight input packets, 1.28 s maximum block accumulation


def pcm(buf,a=0,b=None):
    return np.frombuffer(buf,"<i2")[a:b].copy()


def regions(model,x,base):
    return [[base+r["start"],base+r["end"]] for r in model.speech_regions(x)] if len(x) else []


def envelope(buf):
    x=pcm(buf).astype("i")
    return [int(np.max(np.abs(x[i:i+160]))) for i in range(0,len(x),160)]


def clean(result,n):
    _,over,voice,pairs,isolated,activity=result
    return bool(not isolated and over<.18 and pairs<.08 and voice>=.45 and
                covered_samples(activity.solo)>=.45*n)


class Bank(Evidence):
    """Two disjoint operator-designated spans. A recurring cluster alone has no role."""
    def __init__(self,model,profile,encoder="dual"):
        super().__init__(model,dict(encoder=encoder,isolation="off",trusted=[]),profile)
        self.until=0
        self.recurring=False
        self.unassigned=deque(maxlen=6)
        self.audit=[]

    def observe_interval(self,x,left,confirmed):
        if left<self.until or len(x)==0:
            raise ValueError("Intervals must be disjoint and chronological")
        self.until=left+len(x)
        voice=self.model.speech_regions(x)
        candidates=[]
        for a,b,weak in tiles(voice):
            if weak or b-a<10400:
                continue
            res=self.enc.inspect_guard(x[a:b].tobytes(),enrolling=True)
            ok=clean(res,b-a)
            self.audit.append(dict(start=left+a,end=left+b,eligible=ok,overlap=round(res[1]*100,2)))
            if ok:
                candidates.append((b-a,res[0]))
        if not candidates:
            return
        v=max(candidates,key=lambda item:item[0])[1]
        if not confirmed:
            self.recurring |= any(self.enc.consistent(p,v) for p in self.unassigned)
            self.unassigned.append(v)
            return
        # Trust describes the operator-designated interval only. Never promote
        # a recurring background cluster or learn from verification results.
        if not self.anchors:
            for key,other in self.candidates:
                if self.enc.consistent(other,v):
                    self.anchors=(other,v)
                    self.anchor_ids=(key,left)
                    break
            self.candidates.append((left,v))
        if self.sample is None and (not self.anchors or all(self.enc.consistent(p,v) for p in self.anchors)):
            for r in voice:
                a=r["start"]
                if not r.get("tentative") and r["end"]-a>=48000:
                    y=x[a:a+48000]
                    result=self.enc.inspect_guard(y.tobytes(),enrolling=True)
                    if clean(result,len(y)) and self.enc.consistent(result[0],v):
                        self.sample=y.astype("f")/32768
                        self.sample_id=left
                        break

    def state(self):
        if self.anchors:
            return "two verified anchors" if self.sample is not None else "anchors only · no 3 s sample"
        if self.candidates:
            return "one designated candidate"
        return "recurring voice · role unknown" if self.recurring else "unconfirmed"

    def gate(self,raw,y,left):
        """Keep uncertain extraction. Veto only a clean, scored nonmatch."""
        spans=regions(self.model,raw,left)
        target=regions(self.model,y,left)
        info=dict(start=left,end=left+len(y),raw=spans,extracted=target,reason="uncertain")
        if spans and len(raw)>=7040 and self.anchors:
            res=self.enc.inspect_guard(raw.tobytes())
            info["overlap"]=round(100*res[1],2)
            scores,match=self.enc.compare(self.anchors,res[0],len(raw))
            info.update(scores=scores,match=match)
            if clean(res,len(raw)) and not match:
                return np.zeros_like(y),dict(info,reason="nonmatch veto")
            if match:
                info["reason"]="presence only" if target else "possible attenuation"
        return y,info


def span_source(a,b,activation):
    if activation is None or b<=activation:
        return "raw"
    return "VoxLock" if a>=activation else "raw then VoxLock"


class Integrated(Session):
    def __init__(self,model,config):
        cfg=dict(config)
        choice=cfg.pop("integrated",None)
        if not isinstance(choice,list) or len(choice)!=2:
            raise ValueError("Invalid selection")
        arm,intervals=choice
        if (arm not in ARMS or not isinstance(cfg.get("endpoint"),list) or cfg["endpoint"][:1]!=["G"]
                or not isinstance(intervals,list) or len(intervals)>12 or
                (intervals and (not cfg["replay"] or arm=="H0"))):
            raise ValueError("Invalid integrated session")
        self.pending_refs=deque()
        for pair in intervals:
            if (not isinstance(pair,list) or len(pair)!=2 or
                    not all(type(t) in (float,int) and 0<=t<=180 for t in pair)):
                raise ValueError("Invalid caller interval")
            a,b=[round(t*RATE) for t in pair]
            if b<=a or (self.pending_refs and a<self.pending_refs[-1][1]):
                raise ValueError("Caller intervals must not overlap")
            self.pending_refs.append((a,b))
        self.arm=arm
        self.profile=Profile()
        self.local=instrument(model,self.profile)
        self.cfg=cfg
        super().__init__(self.local,cfg)
        self.config["integrated"]=[arm,intervals]
        self.ev=Bank(self.local,self.profile) if arm!="H0" else None
        self.pipe=Isolation(self.ev) if arm in ARMS[2:] else None
        if self.pipe:
            self.pipe.force=True
        self.inventory.update(verification="dual + pyannote" if self.ev else None,
                              voxlock=lab.version("voxlock") if self.pipe else None)
        self.trace7=Trace(self.stream,self.profile,arm)
        self.raw=bytearray()
        self.extracted=bytearray()
        self.routed=bytearray()
        self.blocks=[]
        self.cursor=0
        self.activation=None
        self.work7=0
        self.max_pending=0
        self.raw_vad=[]
        self.target_vad=[]
        self.shadow=[]

    def discard_audio(self):
        self.raw.clear()
        self.extracted.clear()
        self.routed.clear()
        self.ev=self.pipe=self.trace7=None

    def route7(self,data,final):
        start=len(self.extracted)//2
        if self.pipe:
            data=self.pipe.feed(data,final=final,between_turns=not self.stream.open_turn)
            if self.pipe.stream and self.activation is None:
                self.activation=start
        self.extracted.extend(data)
        stop=len(self.extracted)//2
        sent=len(self.routed)//2
        if stop>len(self.raw)//2 or (final and stop!=len(self.raw)//2):
            raise ValueError("Unbalanced isolation clock")
        while sent<stop:
            active=self.activation is not None and sent>=self.activation
            end=min(stop,sent+BLOCK) if active and self.arm=="H4" else stop
            if active and self.arm=="H4" and end-sent<BLOCK and not final:
                break
            x=pcm(self.raw,sent,end)
            y=pcm(self.extracted,sent,end)
            if active and self.arm=="H4":
                y,info=self.ev.gate(x,y,sent)
                self.blocks.append(info)
            self.routed.extend(y.tobytes())
            sent=end
        self.max_pending=max(self.max_pending,len(self.raw)//2-sent)
        if final and len(self.routed)!=len(self.raw):
            raise ValueError("Undelivered extraction tail")

    def extracted_read(self,a,b):
        # Raw G owns the timing only. Re-decode this exact aligned span in a
        # fresh recognition session. No raw preview or cache is carried across.
        s=Session(self.local,self.cfg)
        tr=Trace(s.stream,self.profile,"H2")
        tr.record(b-a,"VoxLock")
        result=s.feed(bytes(self.extracted[2*a:2*b]),final=True)
        for event in tr.events:
            for part in event["ranges"]:
                part["start"]+=a
                part["end"]+=a
        self.shadow.extend(tr.events)
        return " ".join(c["text"] for c in result["cards"] if c["text"])

    def review_card(self,c):
        a=self.cursor
        b=round(c["end"]*RATE)
        self.cursor=b
        source=span_source(a,b,self.activation)
        ep="raw" if self.arm=="H2" else source
        if self.arm=="H4" and source!="raw":
            source=ep="attributed "+source
        if self.arm=="H2" and source!="raw":
            c.pop("possible_correction_of",None)
            original=bool(c["text"])
            c["text"]=self.extracted_read(max(a,self.activation),b)
            c.update(decoders=["aligned extracted reread"],language=None)
            source="VoxLock"
            if c["boundary"] is not None:
                c["boundary"].update(raw_shadow_text=original,empty=not bool(c["text"]),
                                     disposition="extracted text" if c["text"] else "empty extracted reread")
        x=pcm(self.raw,a,b)
        evidence=dict(status="no verification",probes=[])
        if self.ev and b>a:
            evidence=self.ev.inspect(c["id"],a,x,time.perf_counter())
            if self.ev.anchor_ids and a<self.ev.until:
                evidence.update(status="reference interval",accepted=False)
            if not self.config["integrated"][1] and not self.ev.anchors and a>=self.ev.until:
                self.ev.observe_interval(x,a,False)
        evidence["presence"]=evidence.get("accepted",False)
        evidence["accepted"]=False
        c.update(speaker=evidence,held=True,recognition=source,endpoint_source=ep,
                 sample_start=a,sample_end=b,authorization="presence cannot establish purity"
                 if evidence["presence"] else evidence["status"])
        if c.get("boundary") is not None:
            c["boundary"]["empty"]=not bool(c["text"])

    def feed(self,data,final=False):
        started=time.perf_counter()
        self.raw.extend(data)
        if len(self.raw)>2*RATE*181:
            raise ValueError("Take limit exceeded")
        start=len(self.routed)//2
        self.route7(data,final)
        end=len(self.routed)//2
        active=self.activation is not None
        raw_path=self.arm=="H2" or not active
        path="raw" if raw_path else "attributed VoxLock" if self.arm=="H4" else "VoxLock"
        self.trace7.record(end-start,path)
        buf=self.raw if raw_path else self.routed
        if end>start or final:
            cards,frames,events=[],[],[]
            for i in range(start,end,2560):
                out=super().feed(bytes(buf[2*i:2*min(end,i+2560)]))
                cards.extend(out["cards"])
                frames.extend(out["timeline"]["frames"])
                events.extend(out["timeline"]["events"])
            if final:
                out=super().feed(b"",True)
                cards.extend(out["cards"])
                frames.extend(out["timeline"]["frames"])
                events.extend(out["timeline"]["events"])
            out["cards"]=cards
            out["timeline"].update(frames=frames,events=events)
        else:
            out=dict(cards=[],draft="",timeline=dict(frames=[],events=[],current={},samples=end),
                     stats=dict(language=None,smart=self.last_score,silence=None,endpoint="buffering",
                                calls=self.smart_calls,evidence={}))
        if active and self.arm=="H2":
            out["draft"]=""
        for c in sorted(out["cards"],key=lambda c:c["id"]):
            self.review_card(c)
        # Enrollment takes effect on future packets only.
        while self.pending_refs and self.pending_refs[0][1]<=end:
            a,b=self.pending_refs.popleft()
            self.ev.observe_interval(pcm(self.raw,a,b),a,True)
        left=max(0,end-32000)
        plot=getattr(self,"plot_activity",True)
        raw=regions(self.local,pcm(self.raw,left,end),left) if plot and end>start else []
        target=regions(self.local,pcm(self.extracted,max(self.activation,left),end),
                       max(self.activation,left)) if plot and active and end>start else []
        if plot and end>start:
            self.raw_vad=[r for r in self.raw_vad if r[1]<=left]+raw
            self.target_vad=[r for r in self.target_vad if r[1]<=left]+target
        info=dict(arm=self.arm,start=start,end=end,activation=self.activation,raw=raw,target=target,
                  path=path,reference=self.ev.state() if self.ev else "off",
                  extraction="active" if active else "waiting for reference" if self.pipe else "off",
                  remaining=len(self.pending_refs),pending=len(self.raw)//2-end,gate=self.blocks[-1] if self.blocks else None)
        if self.config["retain"]:
            info["wave"]=base64.b64encode(data).decode()
            if active:
                info["isolated"]=base64.b64encode(self.extracted[start*2:end*2]).decode()
        elif plot:
            # Display peaks without returning samples for unretained takes.
            info.update(peaks=envelope(data),input_start=(len(self.raw)-len(data))//2,
                        ext_peaks=envelope(self.extracted[start*2:end*2]) if active else [])
        out["integrated"]=info
        self.work7+=time.perf_counter()-started
        out["stats"].update(ms=round((time.perf_counter()-started)*1000,1),
            reference=info["reference"],isolation=info["extraction"],ram=lab.memory(),
            rtf=self.work7*RATE/max(1,end),cpu=100*(time.process_time()-self.cpu)/max(.001,time.perf_counter()-self.clock))
        if final:
            self.trace7.stream=None
        out["stats"]["evidence"]=out["cards"][-1]["speaker"] if out["cards"] else {}
        return out
