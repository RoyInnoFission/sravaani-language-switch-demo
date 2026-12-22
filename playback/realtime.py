"""Opt-in Phase 5B lab. Scalar telemetry only. This is never an assistant input."""
from collections import OrderedDict, Counter
from copy import copy
from threading import Lock
from time import perf_counter as clock

import gc
import numpy as np
import onnxruntime as ort

from playback import live_lab as lab
from playback.ablation import AblationSession, Measured, Profile, Isolation, instrument, RATE
from playback.speech_check import covered_samples


class Chunk:
    def __init__(self, original, trace):
        self.original, self.trace = original, trace

    def run(self, *args):
        self.trace.count["neural"] += 1
        return self.trace.profile.run("Vox neural",self.original.run,*args)


class Watched:
    def __init__(self, stream, trace):
        self.stream, self.trace = stream, trace
        stream.vl = copy(stream.vl)
        stream.vl.chunk = Chunk(stream.vl.chunk,trace)
        trace.count["streams"] += 1

    def send(self, kind, *args):
        c = self.trace.count
        c[kind] += 1
        previous = c["neural"]
        out = getattr(self.stream,kind)(*args)
        c["inference" if c["neural"]!=previous else "buffer"] += 1
        c["extracted"] += len(out)
        return out

    def push(self,x):
        if not np.any(x):
            self.trace.count["digital_silence"] += 1
        return self.send("push",x)

    def flush(self):
        return self.send("flush")


class Risk(Isolation):
    """Buffer the current block *before* any clean bypass, including the first intruder."""
    block = 10240  # four 160 ms packets, above the existing minimum probe duration

    def __init__(self, ev):
        super().__init__(ev)
        self.buffer = b""
        self.clean = self.active = 0
        self.reason = "awaiting trusted 3 s"
        self.blocks=[]
        self.offset=0

    def assess(self,pcm):
        ev = self.ev
        if not ev.anchors or len(pcm)<self.block*2:
            return "unverified"
        v,over,voice,conf,isolated,activity = ev.enc.inspect_guard(pcm)
        if isolated or over>=.18 or conf>=.08:
            return "overlap or mixed slots"
        if voice<.45 or covered_samples(activity.solo)<.45*self.block:
            return "insufficient clean evidence"
        if not ev.enc.compare(ev.anchors,v,self.block)[1]:
            return "speaker conflict"
        return "clean"

    def feed(self,pcm,*,final,between_turns):
        if self.ev.sample is None:
            self.offset+=len(pcm)//2
            return pcm
        self.buffer += pcm
        if len(self.buffer)<2*self.block and not final:
            return b""
        data,self.buffer = self.buffer,b""
        if not data:
            return super().feed(b"",final=True,between_turns=False)
        reason = self.ev.profile.run("current block check",self.assess,data)
        self.blocks.append(dict(start=self.offset,end=self.offset+len(data)//2,reason=reason))
        self.offset+=len(data)//2
        self.clean = self.clean+1 if reason=="clean" else 0
        # Two clean blocks and >=1.92 s active before release, only between turns.
        bypass = (reason=="clean" and (not self.stream or
                  (between_turns and self.clean>=2 and self.active>=3)))
        if not self.stream and len(data)<=512:
            # VoxLock cannot reflect-pad an isolated <=256-sample start.
            self.reason="tiny raw tail"
            return data
        # Keep risk decisions private to this pipeline, independent of a late worker.
        self.force = not bypass
        out=super().feed(data,final=final,between_turns=True)
        self.active = self.active+1 if self.stream else 0
        self.reason = ("verified clean bypass" if bypass else
                       "minimum hold" if reason=="clean" else reason)
        return out


class Trace:
    def __init__(self, stream, profile, arm):
        self.stream, self.profile, self.arm = stream,profile,arm
        self.count = Counter()
        self.events, self.ranges = [],[]
        self.fallback = ""
        self.lock = Lock()
        self.cache = OrderedDict()
        self.cursor = self.sent = self.received = 0
        self.onsets = {}
        stream.trace = self
        stream.caption.trace = self
        pipe = stream.caller_audio
        if pipe:
            pipe.observe_stream = lambda s: Watched(s,self)
            original = pipe.feed

            def deliver(pcm, **kw):
                start = self.count["extracted"]
                output = self.profile.run("audio routing",original,pcm,**kw)
                n = self.count["extracted"]-start
                if pipe.status=="unavailable":
                    self.record(len(output)//2,"raw extractor failure")
                else:
                    self.record(n,"VoxLock")
                    self.record(len(output)//2-n,"raw")
                return output
            pipe.feed = deliver

    def balance(self,final):
        if self.sent>self.received or (final and self.sent!=self.received):
            raise ValueError("Unbalanced audio clock")

    def record(self,n,source):
        if n<0:
            raise ValueError("Invalid routing length")
        if n:
            if self.ranges and self.ranges[-1][2]==source:
                self.ranges[-1][1]+=n
            else:
                self.ranges.append([self.sent,self.sent+n,source])
            self.sent+=n

    def route(self,left,right):
        return [dict(start=int(max(left,a)),end=int(min(right,b)),source=s)
                for a,b,s in self.ranges if a<right and b>left]

    def call(self,kind,spans,fn,stream=None,hit=False):
        s = self.stream or stream
        why = getattr(stream,"route_reason",self.fallback)
        sources = [dict(start=int(max(0,a)),end=int(min(b,self.sent)),source="raw") for a,b in spans] if why else [
            r for a,b in spans for r in self.route(a,b)]
        event = dict(kind=kind,turn=getattr(stream,"trace_turn",getattr(s,"turn_id",0)),ranges=sources,
                     active=getattr(stream,"trace_state",getattr(getattr(s,"caller_audio",None),"status","off")),fallback=why,cache=hit)
        def run(x,*args,**kw):
            begin=clock()
            event["samples"]=int(x.size if isinstance(x,np.ndarray) else len(x)//2)
            try:
                return self.profile.run("decode "+kind,fn,x,*args,**kw)
            except Exception:
                event["error"]=True
                raise
            finally:
                event["ms"]=round((clock()-begin)*1000,2)
                with self.lock:
                    self.events.append(event)
        return run

    def emissions(self,kind,left,right,raw):
        s=self.stream
        span=[(s.base+left,s.base+right)]
        key=(s.turn_id,span[0],self.fallback,raw)
        hit=key in self.cache
        if hit:
            self.count["duplicate"]+=1
        reuse=hit and self.arm in "CDE"
        fn=(lambda _:self.cache[key]) if reuse else s.model.asr.emissions
        scores=self.call(kind,span,fn,hit=reuse)(raw)
        if reuse:
            self.count["reused"]+=1
        if scores.nbytes<=8*1024*1024:
            self.cache[key]=scores
            while len(self.cache)>6 or sum(v.nbytes for v in self.cache.values())>16*1024*1024:
                self.cache.popitem(last=False)
        return scores


def lab_encoder(model, arm):
    """Called only by the single-owner lab under its lock, between sessions."""
    gc.collect()  # collect expired stream callbacks and their native model sessions
    asr=model.asr
    if not hasattr(model,"_original_stream"):
        session=asr.encoder
        model._original_stream=(session._model_path,session.get_session_options())
        del session
    path,original=model._original_stream
    desired=2 if arm in ("C","D","E") else original.intra_op_num_threads
    if asr.encoder is not None and asr.encoder.get_session_options().intra_op_num_threads==desired:
        return
    asr.encoder=None
    gc.collect()
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=desired
    opt.enable_cpu_mem_arena=original.enable_cpu_mem_arena
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.graph_optimization_level=original.graph_optimization_level
    asr.encoder=ort.InferenceSession(path,opt,providers=["CPUExecutionProvider"])


def light_encoder(model):
    # Replace only the streaming session in a private shallow copy. Same graph and precision.
    local=copy(model)
    local.asr=copy(model.asr)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.enable_cpu_mem_arena=False
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.graph_optimization_level=model.asr.encoder.get_session_options().graph_optimization_level
    local.asr.encoder=ort.InferenceSession(model.asr.encoder._model_path,opt,providers=["CPUExecutionProvider"])
    return local


def create(model,checks,config,arm,trusted,*,tuned=None):
    if not isinstance(arm,str) or arm not in tuple("SRABCDE") or not all(config.get(k) for k in ("adaptive","language","smart")):
        raise ValueError("Unsupported realtime trial")
    strict=arm=="R"
    if (config["mode"]!=("F" if strict else "C") or config["isolate"]!=strict or
            config["speaker"]!=("strict" if strict else "off") or config["noise"]!="off"):
        raise ValueError("Unexpected base path")
    if trusted and not config["replay"]:
        raise ValueError("Trust intervals require replay")
    if arm in "CDE":
        model=tuned or light_encoder(model)
    if arm in "RS":
        profile=Profile()
        if strict:
            current=copy(checks)
            current.models=copy(checks.load_models())
            for attr,name in (("embedding","ECAPA"),("secondary","WeSpeaker"),("segmentation","pyannote")):
                obj=getattr(current.models,attr)
                if obj is not None:
                    setattr(current.models,attr,Measured(obj,profile,name))
            checks=current
        s=lab.Session(instrument(model,profile),checks,config)
        if strict:
            s.guard.decision=Measured(s.guard.decision,profile,"strict decision")
    else:
        s=AblationSession(model,config,dict(encoder="dual",isolation="on",trusted=trusted))
        profile=s.profile
        if arm=="E":
            s.pipe=s.stream.caller_audio=Risk(s.ev)
        if arm in "BDE":
            s.pipe.threads=1
    s.config={**s.config,"realtime":arm}
    trace=s.audit5=Trace(s.stream,profile,arm)
    stream=s.stream
    detect=stream.speech_regions
    def detect_regions(pcm):
        regions=profile.run("gain + VAD + regions",detect,pcm)
        if regions:
            trace.onsets.setdefault(stream.turn_id,int(stream.base+regions[0]["start"]))
        return regions
    stream.speech_regions=detect_regions
    original=s.feed
    times={}
    def feed(data,final=False):
        t=clock()
        trace.received+=len(data)//2
        if not trace.stream.caller_audio:
            trace.record(len(data)//2,"raw")
        result=original(data,final)
        trace.balance(final)
        result["draftStart"]=trace.onsets.get(stream.turn_id)
        result["draftTurn"]=stream.turn_id
        now=clock()
        for c in sorted(result["cards"],key=lambda item:item["end"]):
            end=round(c["end"]*RATE)
            c["waveform"]=trace.route(trace.cursor,end)
            trace.cursor=end
            times[c["id"]]=now
            if c["speaker"].get("recognition_audio")=="matched_original":
                c["restored"]=True
            if c.get("last") is not None:
                c["endpoint_ms"]=round((trace.received/RATE-c["last"]+now-t)*1000,1)
        if arm=="E":
            for c in result["cards"]:
                c["checks"]=[b for b in s.pipe.blocks if b["start"]<c["sample_end"] and
                             b["end"]>c["sample_start"]]
        for u in result.get("updates",[]):
            card=s.cards[u["id"]]
            if arm=="E" and not card["held"] and any(
                    b["reason"]!="clean" and any(
                        p["start"]<b["end"] and p["end"]>b["start"]
                        for p in card["speaker"].get("probes",[])) for b in card["checks"]):
                card["held"]=u["held"]=True
                card["speaker"].update(accepted=False,status="uncertain_current_block")
            u["authorization_ms"]=round((now-times[u["id"]])*1000,1)
            s.cards[u["id"]]["authorization_ms"]=u["authorization_ms"]
        with trace.lock:
            result["decodes"],trace.events=trace.events,[]
        stats=result["stats"]
        stats.update(ms=round((clock()-t)*1000,2),timings=profile.snapshot(),voxCounts=dict(trace.count),
                     buffered=trace.received-trace.sent,trial=arm,
                     activation=getattr(trace.stream.caller_audio,"reason",stats["isolation"]))
        if final:
            del stream.speech_regions
            trace.cache.clear()
            trace.stream=None
            del s.feed
        return result
    s.feed=feed
    return s
