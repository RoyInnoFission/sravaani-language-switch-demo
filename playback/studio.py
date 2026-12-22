"""Two loopback views sharing model weights and one exclusive microphone lease."""
from pathlib import Path
import re
import time
import numpy as np
from playback.live_lab import LabEngine,server
from playback.caller_review import Designation,classify,preview_supported,matching_fraction
from playback.preservation import Protected
from playback.rehearsal import Rehearsal
from playback.office_recovery import Recovery
from playback.reference_lock import ReferenceLock,ContinuityError

HERE=Path(__file__).resolve().parent


class Studio(Protected):
    def __init__(self,model,owner):
        self.recovery=Recovery()
        self.role=Designation()
        self.locked=None
        self.dialogue=Rehearsal()
        self.events=[]
        self.preview=""
        self.checked=-20000
        self.preview_blocked=False
        self.attempts=0
        self.plot_activity=False
        super().__init__(model,dict(integrated=["H3",[]],protected=["I0","unknown","","",False],
                         endpoint=["G","general"],mode="C",speaker="off",noise="off",language=True,
                         adaptive=True,smart=True,isolate=False,context="faq",scenario=0,
                         capture={},pair=owner,replay=False,retain=False))

    def confirm(self):
        self.role.confirm(self)
        self.locked=ReferenceLock(self)

    def route7(self,data,final):
        left=len(self.routed)
        if self.locked:
            self.locked.check(self)
        elif self.role.confirmed or self.pipe.stream is not None:
            raise ContinuityError("Unexpected enrollment")
        super().route7(data,final)
        if self.locked:
            self.locked.check(self)
        if self.activation is not None:
            if (not self.locked or self.arm!="H3" or
                    self.routed[left:]!=self.extracted[left:]):
                raise ContinuityError("Unexpected input path")

    def view(self,items=(),draft=""):
        stage=self.role.status()
        if self.activation is not None and self.role.confirmed:
            stage="active"
        return dict(stage=stage,cards=list(items),draft=draft,samples=len(self.routed)//2,
                    failure=self.role.pending.reason if self.role.failed else None,
                    failed_reply=self.role.failed,retry_reply=2 if self.role.pending.first else 1,
                    activation=self.activation,route="VoxLock" if stage=="active" else "raw")

    def feed(self,data,final=False):
        setup=self.role.status() in ("first","second")
        out=super().feed(data,final)
        self.dialogue.hear(out["draft"])
        items=[]
        for card in out["cards"]:
            guided=self.role.status() in ("first","second")
            self.role.consider(self,card)
            state=classify(card,self.activation,self.role.confirmed)
            self.dialogue.observe(card["text"],state)
            if not final and self.role.status()=="second":
                self.stream.expected=self.dialogue.ask("When would you like to visit?","datetime")
            elif not final:
                self.stream.expected="general"
            evidence=card["speaker"]
            self.events.append(dict(start=card.get("sample_start"),end=card["sample_end"],
                offset=(card.get("boundary") or {}).get("offset"),status=evidence.get("status"),
                presence=bool(evidence.get("presence")),purity="unknown",
                matching_pct=round(100*matching_fraction(evidence.get("probes",[])),1),
                setup=guided,words=len(card["text"].split()),reason=self.role.pending.reason,
                asr=card.get("recognition"),endpoint=card.get("endpoint_source"),display=state))
            items.append(dict(text=card["text"],state=state,setup=guided))
        draft=out["draft"]
        if items or final or not draft or self.activation is None:
            self.preview=""
            if items or final:
                self.checked=-20000
                self.preview_blocked=False
                self.attempts=0
        elif not self.preview_blocked and len(self.routed)//2-self.checked>=20000:
            self.checked=len(self.routed)//2
            self.preview=draft if preview_supported(self) else ""
            # Do not retry a rejected live caption indefinitely. The final
            # decision always runs independently on the entire aligned span.
            self.attempts+=1
            if not self.preview and self.attempts>=2:
                self.preview_blocked=True
        setup=setup and self.role.status() in ("first","second")
        result=self.view(items,draft if setup else self.preview)
        # Sample-aligned levels only, never audio or recognized text.
        end=result["samples"]
        start=max(self.activation or 0,end-8000)
        self.levels={}
        if self.activation is not None and end>start and hasattr(self,"raw"):
            for key,buf in (("input",self.raw),("routed",self.routed)):
                x=np.frombuffer(buf,dtype="<i2",count=end-start,offset=2*start).astype(float)
                self.levels[key]=round(float(np.sqrt(np.mean(x*x))),1)
        if not final and self.activation is not None:
            self.recovery.update(self,self.events[-len(items):] if items else [],end)
            result["awaiting_quiet"]=self.recovery.pending
            result["recovered_at"]=self.recovery.last_reset
        result["checking"]=bool(self.activation is not None and draft and not self.preview)
        return result

    def discard_audio(self):
        self.locked=None
        self.preview=""
        self.role=None
        self.dialogue=None
        super().discard_audio()


class Shared(LabEngine):
    def __init__(self):
        import threading
        super().__init__()
        self.lock=threading.RLock()
        self.last_trace=[]

    def request(self,*args,**kwargs):
        with self.lock:
            if isinstance(self.session,Studio):
                raise server.ClientError(409,"Office microphone in use.")
            return super().request(*args,**kwargs)

    def terminal(self,reason):
        if self.last_trace:
            self.last_trace[-1]["ended"]=reason

    def clear(self):
        if isinstance(self.session,Studio) and self.session.ev:
            if self.last_trace and "ended" not in self.last_trace[-1]:
                self.terminal("idle_timeout" if time.monotonic()-self.touched>180 else "cleared")
            self.session.discard_audio()
        super().clear()

    def studio(self,action,owner,seq,data,stop_reason=None,setup_after=0):
        with self.lock:
            if action=="start":
                if self.stream or seq:
                    raise ValueError("Busy")
                self.clear()
                self.session=Studio(self.model,owner)
                self.last_trace=[]
                self.owner=owner
                self.stream=self.session.stream
                self.touched=time.monotonic()
                return self.session.view()
            if owner!=self.owner or not isinstance(self.session,Studio):
                raise ValueError("Expired")
            if action=="release":
                self.terminal(stop_reason or "released")
                self.clear()
                return {}
            if not self.stream or seq!=self.sequence:
                self.terminal("packet_gap")
                self.clear()
                raise ValueError("Interrupted")
            if action=="retry" and not self.session.role.failed:
                raise ValueError("No failed setup reply")
            if action=="confirm" and self.session.role.status()!="confirm":
                raise ValueError("No pending confirmation")
            self.touched=time.monotonic()
            try:
                if action in ("confirm","retry"):
                    if action=="confirm":
                        self.session.confirm()
                    else:
                        if not 0<=setup_after<=181*16000:
                            raise ValueError("Bad setup clock")
                        self.session.role.retry(self.session)
                        self.session.role.floor=max(self.session.role.floor,setup_after)
                        self.session.stream.expected="datetime" if self.session.role.pending.first else "general"
                    result=self.session.view()
                    self.last_trace.append(dict(action=action,seq=seq,stage=result["stage"],
                        samples=result["samples"],path=result["route"],starts=self.session.pipe.count,cards=[]))
                    return result
                previous=len(self.session.events)
                result=self.session.feed(data,action=="finish")
                self.last_trace.append(dict(action=action,seq=seq,stage=result["stage"],samples=result["samples"],
                    idle_floor=self.session.recovery.last_idle,
                    memory_reset=self.session.recovery.last_reset,
                    rms=self.session.levels,draft_words=len(result["draft"].split()),reason=self.session.role.pending.reason,
                    activation=result["activation"],path=result["route"],starts=self.session.pipe.count,
                    cards=self.session.events[previous:]))
                if len(self.last_trace)>1500:
                    del self.last_trace[:100]
                self.sequence+=1
                if action=="finish":
                    self.terminal(stop_reason or "finish")
                    self.clear()
                return result
            except Exception as exc:
                self.terminal("isolation_failure" if isinstance(exc,ContinuityError) else "processing_error")
                self.clear()
                raise


class StudioHandler(server.Handler):
    def do_GET(self):
        if not self.valid_host():
            return self.send_json(403,{})
        if self.path=="/":
            return self.send_data(200,(HERE/"studio.html").read_bytes(),"text/html; charset=utf-8")
        if self.path=="/studio.js":
            return self.send_data(200,(HERE/"studio.js").read_bytes(),"text/javascript; charset=utf-8")
        if self.path in ("/health","/mic-worklet.js"):
            return super().do_GET()
        self.send_json(404,{})

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin")!="http://"+self.server.authority:
            return self.send_json(403,{})
        if self.path not in ("/api/start","/api/audio","/api/finish","/api/confirm","/api/retry","/api/release"):
            return self.send_json(404,{})
        try:
            action=self.path.split("/")[-1]
            owner=self.headers.get("X-Stream-Id","")
            n=int(self.headers.get("Content-Length","0"))
            seq=int(self.headers["X-Sequence"])
            if (not re.fullmatch("[a-f0-9-]{36}",owner) or not 0<=n<=5120 or n%2
                    or (action=="audio")!=bool(n)):
                raise ValueError
            self.connection.settimeout(10)
            data=self.rfile.read(n)
            if len(data)!=n:
                raise ValueError
            reason=self.headers.get("X-Stop-Reason")
            if reason not in ("operator_stop","capture_limit","page_exit","device_lost","audio_gap",
                              "network_timeout","audio_error","sync_error","client_error"):
                reason=None
            out=self.server.engine.studio(action,owner,seq,data,reason,int(self.headers.get("X-Setup-After","0")))
            out.update(session=owner,sequence=seq,action=action)
        except ContinuityError:
            return self.send_json(409,dict(failure="isolation"))
        except (ValueError,TypeError,OSError):
            return self.send_json(409,{})
        except Exception:
            return self.send_json(500,{})
        self.send_json(200,out)
