"""Two loopback views sharing model weights and one exclusive microphone lease."""
from pathlib import Path
import re
import time
from playback.live_lab import LabEngine,server
from playback.caller_review import Designation,classify,corroborate
from playback.preservation import Protected
from playback.rehearsal import Rehearsal

HERE=Path(__file__).resolve().parent


class Studio(Protected):
    def __init__(self,model,owner):
        self.role=Designation()
        self.dialogue=Rehearsal()
        self.events=[]
        super().__init__(model,dict(integrated=["H3",[]],protected=["I0","unknown","","",False],
                         endpoint=["G","general"],mode="C",speaker="off",noise="off",language=True,
                         adaptive=True,smart=True,isolate=False,context="faq",scenario=0,
                         capture={},pair=owner,replay=False,retain=False))

    def view(self,items=(),draft=""):
        stage=self.role.status()
        if self.activation is not None and self.role.confirmed:
            stage="active"
        return dict(stage=stage,cards=list(items),draft=draft)

    def feed(self,data,final=False):
        out=super().feed(data,final)
        self.dialogue.hear(out["draft"])
        items=[]
        for card in out["cards"]:
            self.role.consider(self,card)
            state=classify(card,self.activation,self.role.confirmed)
            if state=="complete" and not corroborate(self,card):
                state="uncertain"
            self.dialogue.observe(card["text"],state)
            if not final and self.role.status()=="second":
                self.stream.expected=self.dialogue.ask("When would you like to visit?","datetime")
            elif not final:
                self.stream.expected="general"
            self.events.append((card["sample_end"],state))
            items.append(dict(text=card["text"],state=state))
        return self.view(items,out["draft"])

    def discard_audio(self):
        self.role=None
        self.dialogue=None
        super().discard_audio()


class Shared(LabEngine):
    def __init__(self):
        import threading
        super().__init__()
        self.lock=threading.RLock()

    def request(self,*args,**kwargs):
        with self.lock:
            if isinstance(self.session,Studio):
                raise server.ClientError(409,"Office microphone in use.")
            return super().request(*args,**kwargs)

    def clear(self):
        if isinstance(self.session,Studio) and self.session.ev:
            self.session.discard_audio()
        super().clear()

    def studio(self,action,owner,seq,data):
        with self.lock:
            if action=="start":
                if self.stream or seq:
                    raise ValueError("Busy")
                self.clear()
                self.session=Studio(self.model,owner)
                self.owner=owner
                self.stream=self.session.stream
                self.touched=time.monotonic()
                return self.session.view()
            if owner!=self.owner or not isinstance(self.session,Studio):
                raise ValueError("Expired")
            if action=="release":
                self.clear()
                return {}
            if not self.stream or seq!=self.sequence:
                self.clear()
                raise ValueError("Interrupted")
            self.touched=time.monotonic()
            try:
                if action=="confirm":
                    self.session.role.confirm(self.session)
                    return self.session.view()
                result=self.session.feed(data,action=="finish")
                self.sequence+=1
                if action=="finish":
                    self.clear()
                return result
            except Exception:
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
        if self.path not in ("/api/start","/api/audio","/api/finish","/api/confirm","/api/release"):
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
            out=self.server.engine.studio(action,owner,seq,data)
        except (ValueError,TypeError,OSError):
            return self.send_json(409,{})
        except Exception:
            return self.send_json(500,{})
        self.send_json(200,out)
