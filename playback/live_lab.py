"""Loopback-only microphone lab. Never publish transcripts to the dialogue API."""
from copy import copy
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from benchmarks.phase4a import RumbleFilter
from playback import live_server as server
from playback.caller_isolation import isolation_available, isolation_model
from playback.speech_check import CallerIdentity, SpeakerGuard
from playback.turn_routing import TurnStream
from playback.voice_fusion import VoicePrint

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/".local-demo/phase4b/observations.jsonl"
FILTERS = {"off": lambda: None, "rumble": RumbleFilter}
TAGS = {"correct", "missing", "incorrect", "background", "rejected", "early", "late", "latency"}
CLOCK = time.perf_counter


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def memory():
    if os.name == "nt":
        import ctypes as c
        counters = (c.c_size_t*10)()
        counters[0] = c.sizeof(counters)
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), counters, c.sizeof(counters)):
            return round(counters[2]/1048576, 1)
    elif Path("/proc/self/statm").is_file():
        return round(int(Path("/proc/self/statm").read_text().split()[1])*os.sysconf("SC_PAGE_SIZE")/1048576, 1)


def validate(config):
    flags = {"smart", "adaptive", "language", "isolate", "replay", "retain"}
    if not isinstance(config, dict) or set(config) != flags | {
            "mode", "noise", "speaker", "context", "pair", "scenario", "capture"}:
        raise ValueError("Missing lab options")
    if any(type(config[k]) is not bool for k in flags):
        raise ValueError("Invalid switch")
    mode = config["mode"]
    voice = config["speaker"]
    if (mode not in tuple("ABCDEF") or voice not in ("off", "conditional", "strict")
            or config["noise"] not in FILTERS or config["context"] not in ("faq","confirmation","doctor","symptoms")
            or not re.fullmatch("[a-f0-9-]{36}", config["pair"])
            or config["scenario"] not in range(12)
            or not isinstance(config["capture"], dict)
            or not set(config["capture"]) <= {"echoCancellation","noiseSuppression","autoGainControl","sampleRate"}
            or any(type(v) not in (bool,int) for v in config["capture"].values())):
        raise ValueError("Invalid configuration")
    if mode in ("A","B") and (voice != "off" or any(config[k] for k in ("language","adaptive","smart"))):
        raise ValueError("Raw and VAD modes use mixed decoding")
    if (config["smart"] and not config["adaptive"]) or (config["isolate"] and voice == "off"):
        raise ValueError("Unsupported pairing")
    if config["replay"] and not config["retain"]:
        raise ValueError("Replay requires opt-in")
    return config


class DiagnosticGuard(SpeakerGuard):
    """Expose only scalar scores against references available before the probe."""
    latest = None

    def scores(self):
        identity = self.identity
        anchors = [a for a in (identity.reference, identity.confirmation) if isinstance(a, VoicePrint)]
        if not anchors or not self.evidence:
            return {}
        vector = self.evidence[-1][0]
        if not isinstance(vector, VoicePrint) or any(a.telephone != vector.telephone for a in anchors):
            return {}
        def mean_cosine(arrays, probe):
            return round(float(np.mean([a @ probe/(np.linalg.norm(a)*np.linalg.norm(probe))
                                        for a in arrays])), 3)
        return dict(ecapa=mean_cosine([a.original for a in anchors], vector.original),
                    wespeaker=mean_cosine([a.joint[192:] for a in anchors], vector.joint[192:]))

    def decision(self, turn, *, has_transcript=True):
        self.collect()
        scores = self.scores() if self.turn == turn else {}
        result = super().decision(turn, has_transcript=has_transcript)
        self.latest = {**result, **scores}
        return self.latest


class LabTurns(TurnStream):
    """E observes the same raw turn in parallel. Only strict mode gates TurnStream."""
    def __init__(self, model, config, guard):
        self.shadow = guard if config["speaker"] == "conditional" else None
        self.fixed_pause = not config["adaptive"]
        self.observed_end = None
        self.decisions = {}
        self.drops = []
        super().__init__(model, speaker_guard=None if self.shadow else guard,
                         detect_language=config["language"], browser_preview=True,
                         endpoint_context=config["context"])
        if self.shadow and guard.caller_audio:
            self.caller_audio = guard.caller_audio

    def pause_boundary(self, pcm, regions):
        if self.fixed_pause:
            previous, boundary = self.last_voice, None
            for r in [*regions, {"start":len(pcm),"end":None}]:
                if previous is not None and self.base+r["start"]-previous >= 9600:
                    boundary = previous+9600
                    break
                if r["end"] is not None:
                    previous = self.base+r["end"]
        else:
            previous, boundary = super().pause_boundary(pcm, regions)
        limit = len(pcm) if boundary is None else max(0, boundary-self.base)
        current = [r for r in regions if r["start"] < limit]
        if current:
            self.observed_end = self.base+current[-1]["end"]
            if self.shadow:
                source = self.source_pcm if self.caller_audio else pcm
                self.shadow.observe(self.turn_id, source[:limit], current, self.base)
        return previous, boundary

    def paused_candidates(self, *args, **kwargs):
        rows = super().paused_candidates(*args, **kwargs)
        if self.fixed_pause:
            self.pause_samples = 9600
            self.pause_policy = dict(self.pause_policy, cue="fixed", wait_ms=600)
        return rows

    def advance(self, n, disposition="no_vad"):
        if disposition in ("weak_evidence","no_transcript") and self.observed_end is not None and self.observed_end > self.base:
            self.drops.append(dict(reason=disposition, endpoint_s=(self.base+n)/16000))
        if self.shadow and disposition not in ("no_vad","pending_turn"):
            if disposition == "unguarded":
                key = self.turn_id-1
                self.decisions[key] = self.shadow.decision(key)
            self.shadow.reset_turn()
        return super().advance(n, disposition)


class Direct:
    """A uses manual boundaries. B closes after 600 ms of actual trailing silence."""
    def __init__(self, model, vad):
        self.model, self.vad = model, vad
        self.pcm = np.empty(0, dtype="<i2")
        self.input_samples = self.preview_at = 0
        self.observed_end = None
        self.preview = ""

    def feed(self, data, final):
        x = self.pcm = np.concatenate((self.pcm, np.frombuffer(data, "<i2")))
        self.input_samples += len(data)//2
        regions = self.model.speech_regions(x) if self.vad and len(x) else []
        if regions:
            self.observed_end = self.input_samples-len(x)+regions[-1]["end"]
        pause = bool(regions and len(x)-regions[-1]["end"] >= 9600)
        closing = final or pause or len(x) >= 15*16000
        if closing or len(x)-self.preview_at >= 8000:
            spans = [(r["start"],r["end"]) for r in regions] if self.vad else [(0,len(x))]
            self.preview = " ".join(self.model.asr.transcribe(x[a:b].tobytes(),"mixed")
                                    for a,b in spans if b-a >= 512).strip()
            self.preview_at = len(x)
        turns = []
        if closing and len(x) and (regions or not self.vad):
            turns.append(dict(transcript=self.preview, endpoint_s=self.input_samples/16000,
                              reason="stop" if final else "silence" if pause else "capacity"))
        if closing:
            self.pcm = x[:0]
            self.preview_at, self.preview = 0, ""
        return dict(turns=turns, live_preview={"text":self.preview})


class Session:
    def __init__(self, model, checks, config):
        self.config = validate(config)
        self.started = timestamp()
        encoder = getattr(getattr(model.asr, "encoder", None), "_model_path", None)
        self.inventory = dict(
            manifest_sha256=sha256((ROOT/"benchmarks/phase01-models.json").read_bytes()).hexdigest(),
            encoder=Path(encoder).name if encoder else "unreported",
            asr="SraVaani 1.0 CTC", vad="Silero v6" if config["mode"]!="A" else None,
            endpoint="Smart Turn 3.2" if config["smart"] else None,
            verification="ECAPA + WeSpeaker ResNet34 LM / trained + pyannote 3.0" if config["speaker"]!="off" else None,
            voxlock=version("voxlock") if config["isolate"] else None,
            filters="Butterworth HP4 180 Hz" if config["noise"]=="rumble" else None,
            audio="16000 Hz mono PCM16", packet_ms=160,
            options={k:os.environ.get("SRAVAANI_"+k) for k in (
                "HI_FINAL","EN_FINAL","BENGALI_PRECISION","MATCH_TRANSCRIPT_LANGUAGE",
                "REQUIRE_CALLER_MATCH","CALLER_FUSION","SPEAKER_CHANGES")})
        self.filter = FILTERS[config["noise"]]()
        self.samples = self.work = self.count = self.smart_calls = 0
        self.last_score = self.reason = self.guard = None
        self.cards = {}
        local = copy(model)
        if config["smart"] and (not model.completion_model or model.completion_model.session is None):
            raise server.ClientError(409, "Smart Turn unavailable. Disable it to continue.")
        def score(x):
            self.smart_calls += 1
            self.last_score = model.completion_model(x)
            return self.last_score
        local.completion_model = score if config["smart"] else None
        if config["speaker"] != "off":
            models = checks.load_models()
            if models.secondary is None or models.segmentation is None:
                raise server.ClientError(409, "Dual verification or overlap model unavailable.")
            if config["isolate"]:
                if not isolation_available():
                    raise server.ClientError(409, "VoxLock checkpoints unavailable.")
                isolation_model()
            self.guard = DiagnosticGuard(checks, CallerIdentity(isolate_caller=config["isolate"]), require_match=True)
        self.stream = (Direct(local,config["mode"]=="B") if config["mode"] in ("A","B")
                       else getattr(self,"turn_class",LabTurns)(local,config,self.guard))
        self.cpu = time.process_time()
        self.clock = CLOCK()

    def feed(self, data, final=False):
        start = CLOCK()
        self.samples += len(data)//2
        if self.filter and data:
            data = self.filter.apply(np.frombuffer(data,"<i2")).tobytes()
        s = self.stream
        result = s.feed(data, final=final)
        guard = self.guard
        cards = []
        for turn in result["turns"] + result.get("rejected_turns", []):
            evidence = turn.get("speaker") or getattr(s,"decisions",{}).pop(turn.get("id"),{})
            held = bool(evidence and not evidence["accepted"])
            cards.append(dict(text=turn.get("transcript",""), held=held, speaker=evidence,
                              language=turn.get("language"), reason=turn["reason"], end=turn["endpoint_s"],
                              last=turn.get("last_speech_s"), decoders=turn.get("decoders",[])))
        if isinstance(s, LabTurns):
            for drop in s.drops:
                if not any(c["end"]==drop["endpoint_s"] for c in cards):
                    cards.append(dict(text="",held=True,speaker={},reason=drop["reason"],end=drop["endpoint_s"]))
            s.drops.clear()
        if final and not cards and not self.count and self.samples:
            cards.append(dict(text="",held=True,speaker={},reason="no output",end=self.samples/16000))
        for card in sorted(cards,key=lambda c:c["end"]):
            self.count += 1
            card.update(id=self.count, timestamp=timestamp())
            self.reason = card["reason"]
            self.cards[self.count] = card
        self.work += CLOCK()-start
        lang = (result.get("live_route") or {}).get("language") if self.config["language"] else None
        if not self.config["language"]:
            for card in cards:
                card["language"] = None
        draft = (result.get("live_preview") or {}).get("text") or " ".join(
            p["text"] for p in result.get("partial",[]))
        silence = None if s.observed_end is None else max(0,self.samples-s.observed_end)/16
        stats = dict(ms=round(1000*(CLOCK()-start),1), rtf=round(self.work*16000/max(1,self.samples),3),
                     cpu=round(100*(time.process_time()-self.cpu)/max(.001,CLOCK()-self.clock),1),
                     ram=memory(), silence=silence, smart=self.last_score, calls=self.smart_calls,
                     endpoint=self.reason, filter=self.config["noise"], isolation="off",
                     reference="off", language=lang, evidence={})
        if guard:
            identity = guard.identity
            stats.update(reference="ready" if identity.reference is not None else
                         "one candidate" if identity.provisional_bank else "learning",
                         isolation=guard.isolation_status, evidence=guard.latest or {},
                         probe=guard.status)
        for card in cards:
            card["stats"] = stats
        if final:
            self.stream = self.guard = None
        return dict(cards=cards, draft=draft, stats=stats)


class LabEngine(server.Engine):
    session = None

    def clear(self):
        if self.session and hasattr(self.session, "close"):
            self.session.close()
        super().clear()
        self.session = None

    def request(self, action, owner, seq, data, lang, **kwargs):
        with self.lock:
            self.last_use = time.monotonic()
            if action == "start":
                if self.stream and owner != self.owner:
                    raise server.ClientError(409, "Another microphone is active.")
                self.clear()
                config = json.loads(lang)
                if not isinstance(config,dict):
                    raise ValueError("Invalid options")
                integrated=getattr(self,"integrated_only",False)
                if integrated and ("integrated" not in config or "realtime" in config or "ablation" in config):
                    raise ValueError("Integrated session required")
                if "realtime" in config or "_original_stream" in vars(self.model):
                    from playback.realtime import lab_encoder
                    lab_encoder(self.model,config.get("realtime"))
                if getattr(self,"endpoint_only",False):
                    from playback.endpoint_lab import Session as EndpointSession
                    if "endpoint" not in config:
                        raise ValueError("Endpoint session required")
                    if getattr(self,"preservation_only",False):
                        from playback.preservation import Protected
                        selected=Protected
                        if config.pop("reuse",False):
                            from playback.economy import Economy
                            selected=Economy
                        self.session=selected(self.model,config)
                        self.session.config["reuse"]=selected is not Protected
                    elif integrated:
                        from playback.integrated import Integrated
                        self.session=Integrated(self.model,config)
                    else:
                        self.session=EndpointSession(self.model,config)
                elif "realtime" in config:
                    from playback.realtime import create
                    arm=config.pop("realtime")
                    experiment=config.pop("ablation",{})
                    if not isinstance(experiment,dict):
                        raise ValueError("Invalid controls")
                    if arm!="R" and self.speech_checks.models:
                        from playback.speech_check import speaker_encoder
                        self.speech_checks.models=None
                        speaker_encoder.cache_clear()
                        isolation_model.cache_clear()
                    self.session=create(self.model,self.speech_checks,config,arm,experiment.get("trusted",[]),tuned=self.model)
                elif "ablation" in config:
                    from playback.ablation import AblationSession
                    experiment = config.pop("ablation")
                    if (config.get("mode")!="C" or config.get("speaker")!="off"
                            or config.get("isolate") or config.get("noise")!="off"):
                        raise ValueError("Ablation requires the common ASR path")
                    if (not config.get("replay") and isinstance(experiment,dict)
                            and experiment.get("trusted")):
                        raise ValueError("Only confirm intervals on replay")
                    # Release legacy enrollment assets before an independent encoder run.
                    if self.speech_checks and self.speech_checks.models:
                        from playback.speech_check import speaker_encoder
                        self.speech_checks.models = None
                        speaker_encoder.cache_clear()
                        isolation_model.cache_clear()
                    self.session = AblationSession(self.model, config, experiment)
                else:
                    self.session = Session(self.model,self.speech_checks,config)
                self.owner, self.stream = owner, self.session.stream
                self.touched = self.last_use
                return dict(ready=True)
            if owner != self.owner or self.session is None:
                raise server.ClientError(409,"Expired session.")
            self.touched = self.last_use
            if action == "release":
                self.clear()
                return {}
            if self.last and self.last[:2] == (seq,action):
                return self.last[2]
            if not self.stream or seq != self.sequence or action not in ("audio","finish"):
                raise server.ClientError(409,"Interrupted audio sequence.")
            try:
                result = self.session.feed(data, action=="finish")
            except Exception:
                self.clear()
                raise
            self.sequence += 1
            self.last = (seq,action,result)
            if action=="finish":
                self.stream = None
                if getattr(self,"integrated_only",False):
                    self.session.discard_audio()
                if hasattr(self.session,"ev"):
                    # Ratings use scalar cards only. Release session audio and reference vectors.
                    self.session.ev = self.session.pipe = None
                if self.session.config["isolate"]:
                    isolation_model.cache_clear()
            return result

    def rate(self, owner, payload):
        with self.lock:
            if not self.session or self.owner != owner:
                raise server.ClientError(409,"Session expired.")
            s = self.session
            card = s.cards.get(payload["id"])
            tags, expected = payload["tags"], payload["expected"]
            allowed=TAGS
            if "endpoint" in s.config:
                from playback.endpoint_lab import TAGS as allowed
                if "integrated" in s.config:
                    from playback.integrated import TAGS as extra
                    allowed=allowed|extra
            if (not card or not isinstance(tags,list) or not set(tags)<=allowed
                    or not isinstance(expected,str) or len(expected)>2000 or not (tags or expected.strip())):
                raise ValueError("Invalid review")
            if card.get("speaker",{}).get("status")=="pending":
                raise server.ClientError(409,"The speaker probe is still running.")
            record = dict(session=owner, started=s.started, rated=timestamp(), config=s.config,
                          inventory=s.inventory, turn=card, tags=tags, expected=expected)
            LOG.parent.mkdir(parents=True,exist_ok=True)
            path = LOG
            if "endpoint" in s.config:
                marks=payload.get("marks",[])
                if (not isinstance(marks,list) or len(marks)>120 or
                        any(type(m) is not int or m<0 or m>s.samples for m in marks)):
                    raise ValueError("Invalid boundary marks")
                record["expected_samples"]=sorted(set(marks))
                for field in ("delivery_ms","queue_ms"):
                    value=payload.get(field)
                    if type(value) in (float,int) and 0<=value<=600000:
                        record[field]=round(value,2)
                phase="phase7a" if "integrated" in s.config else "phase6b"
                if "protected" in s.config:
                    phase="phase7b"
                path=ROOT/".local-demo"/phase/"observations.jsonl"
                path.parent.mkdir(parents=True,exist_ok=True)
            elif "realtime" in s.config:
                path = ROOT/".local-demo/phase5b/observations.jsonl"
                path.parent.mkdir(parents=True,exist_ok=True)
            elif "ablation" in s.config:
                path = ROOT/".local-demo/phase5a/observations.jsonl"
                path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("a",encoding="utf8") as f:
                f.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+"\n")
            return {"saved":True}


class LabServer(server.Server):
    def service_actions(self):
        if not self.engine.lock.acquire(blocking=False):
            return
        try:
            if self.engine.owner and time.monotonic()-self.engine.touched > (180 if self.engine.stream else 3600):
                self.engine.clear()
        finally:
            self.engine.lock.release()


class LabHandler(server.Handler):
    def do_GET(self):
        if self.path == "/api/models" and self.valid_host():
            engine = self.server.engine
            checks = engine.speech_checks.models
            smart = engine.model.completion_model
            from playback.bengali_final import _load
            from playback.final_reading import english_model
            ev = getattr(engine.session,"ev",None)
            return self.send_json(200, dict(ablation=ev.enc.kind if ev else None,
                extracted=bool(ev and ev.vox is not None), precision=bool(_load.cache_info().currsize and _load()),
                english=bool(english_model.cache_info().currsize), smart=bool(smart and smart.session is not None),
                voice=bool(checks and checks.secondary and checks.segmentation),
                vox=isolation_available(), loaded=bool(isolation_model.cache_info().currsize)))
        if self.path not in ("/","/health","/mic-worklet.js"):
            return self.send_json(404,{})
        return super().do_GET()

    def do_POST(self):
        if self.path == "/api/start":
            del self.headers["X-Language"]
            self.headers["X-Language"] = self.headers.get("X-Lab-Config", "{}")
        if self.path in ("/api/start","/api/audio","/api/finish","/api/release"):
            return super().do_POST()
        if self.path!="/api/rate":
            return self.send_json(404,{})
        if not self.valid_host() or self.headers.get("Origin")!="http://"+self.server.authority:
            return self.send_json(403,{})
        try:
            n=int(self.headers["Content-Length"])
            if not 0<n<=16000:
                raise ValueError
            self.connection.settimeout(10)
            payload=json.loads(self.rfile.read(n))
            self.send_json(200,self.server.engine.rate(self.headers.get("X-Stream-Id"),payload))
        except server.ClientError as exc:
            self.send_json(exc.status,{"error":str(exc)})
        except (ValueError, KeyError, TypeError, OSError):
            self.send_json(400,{"error":"Check the observation and local file access."})
