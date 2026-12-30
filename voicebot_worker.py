"""Local PCM worker compatible with voice_agent.phone_recognition's HTTP contract.

Run on the same host as the gateway; set its asr_url to http://127.0.0.1:8104.
The automatic mode returns the mixed transcript and reply language for each turn.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

from detector import LANGUAGES, RATE
from playback.asr_events import AsrEvents, EXPECTED_FIELDS, MAX_REFERENCE_SAMPLES, serve_events
from playback.caller_isolation import isolation_available
from playback.live_decoder import Stream
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel, TurnStream, span_decision
from playback.turn_endpoint import CONTEXT_MS
from uuid import UUID
from tdt15.pace import PaceTotals, speed_fields


ENABLE_CALLER_ISOLATION = os.environ.get("SRAVAANI_CALLER_ISOLATION") == "on"
CHANNEL_LAYOUTS = ("mono", "caller_left", "caller_right")


def caller_track(pcm, layout):
    """Select the near end of a declared dual-track call before VAD and ASR."""
    if layout not in CHANNEL_LAYOUTS or len(pcm) % (2 if layout == "mono" else 4):
        raise ValueError("Invalid PCM channel layout or incomplete sample frame")
    if layout == "mono":
        return pcm
    index = 0 if layout == "caller_left" else 1
    return np.frombuffer(pcm, dtype="<i2")[index::2].tobytes()


def verified_output(result):
    safe = dict(result)
    safe["partial"] = []
    if result.get("live_route") is not None:
        safe["live_route"] = {"pending": True}
    for turn in result["turns"]:
        speaker = turn.get("speaker") or {}
        if not all(speaker.get(k) for k in ("accepted", "reference_ready", "voice_match")):
            safe["turns"], safe["committed"] = [], []
            safe["rejected_turns"] = [*result.get("rejected_turns", []), {
                "id": turn["id"], "interruption": 0, "speaker": {**speaker, "accepted": False},
                "last_speech_s": turn["last_speech_s"], "endpoint_s": turn["endpoint_s"],
                "reason": turn["reason"]}]
            safe.pop("verified_interruption", None)
            safe["interruption"] = 0
            break
    if not safe["turns"]:
        safe["committed"] = []
    return safe


def final_result(spans, turns, audio_bytes, started, *, detect_language=True):
    if len(turns) == 1:
        route = turns[0]
    else:
        route = span_decision(spans) if detect_language else {"language": None}
        if detect_language and turns and "switch_reason" in turns[-1]:
            # Concatenating several answers must not manufacture a new vote.
            route.update({k: v for k, v in turns[-1].items()
                          if k.startswith("switch_") or k in ("language", "decisive")})
    return {"text": " ".join(s["text"] for s in spans), "language": route["language"],
            **speed_fields(route),
            "interruption": int(any(t.get("interruption") == 1 for t in turns)),
            "turn_route": route, "turns": turns, "spans": spans,
            **({"speaker": route["speaker"]} if "speaker" in route else {}),
            "language_mode": "automatic_turn" if detect_language else "asr_only",
            "elapsed_ms": round((time.monotonic()-started)*1000), "audio_ms": audio_bytes/32}


def transcribe(model, pcm, language, field=None):
    if language not in (*model.languages, "auto") or field not in (None, "phone", "number", "patient_name"):
        raise ValueError("Select language=hi, bn or en and optional field=phone, number or patient_name")
    if not 3200 <= len(pcm) <= 960000 or len(pcm) % 2:
        raise ValueError("Expected 0.1–30 seconds of mono PCM16 little endian at 16000 Hz")
    started = time.monotonic()
    if field == "patient_name":
        if language != "bn":
            raise ValueError("Use language=bn for Bengali patient names")
        from playback.bengali_patient import review
        result = transcribe(model, pcm, language)
        name = review(result["text"], np.frombuffer(pcm, dtype="<i2"), model, field=field)
        if name:
            result["bengali_name"] = name
        return result
    if field == "number":
        if language == "auto" or len(pcm) > 96000:
            raise ValueError("Select a number language and use at most three seconds")
        if not hasattr(type(model), "utterance"):
            from playback.number_ctc import decode_number
            return decode_number(model, pcm, language)
    if hasattr(type(model), "utterance") and (field or language != "auto"):
        return {**model.utterance(pcm, language, field), "interruption": 0}
    if language == "auto" and field is None:
        stream = getattr(type(model), "stream_class", TurnStream)(model)
        result = stream.feed(pcm, final=True)
        return {**final_result(result["committed"], result["turns"], len(pcm), started),
                "speech_detected": stream.heard_speech, "silence": result["silence"]}
    if field == "phone":
        # Preserve the gateway's alternate number-word recognition contract.
        # Unmasked CTC is evidence only; gateway still checks conflicting digits.
        samples = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        if not model.speech_regions(np.frombuffer(pcm,dtype="<i2")):
            text = ""
        else:
            ids = model.asr.emissions(pcm).argmax(axis=1)
            keep = (ids != model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
            text = model.asr.sp.decode(ids[keep].astype(int).tolist())
        spans = []
    else:
        spans = Stream(model, language).feed(pcm, final=True)["committed"]
        text = " ".join(span["text"] for span in spans if span["text"])
    return {"text": text, "language": language, "spans": spans, "interruption": 0,
            "language_mode": "native_phone_candidate" if field == "phone" else "acoustic_code_switch",
            "elapsed_ms": round((time.monotonic()-started)*1000), "audio_ms": len(pcm)/32}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def log_message(self, *args):
        pass

    def reply(self, status, result):
        body = json.dumps(result, ensure_ascii=False).encode("utf8")
        self.send_response(status)
        if status >= 400:
            # A rejected packet may still have unread body bytes.
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def authorized(self):
        # Server-to-server only; never allow a browser origin or DNS rebinding.
        return self.headers.get("Host") == self.server.authority and not self.headers.get("Origin")

    def do_GET(self):
        if not self.authorized():
            return self.reply(403, {"detail": "Local gateway access only"})
        if self.headers.get("Transfer-Encoding") or self.headers.get_all("Content-Length", []) not in ([], ["0"]):
            return self.reply(400, {"detail": "Unexpected request body"})
        if urlsplit(self.path).path == "/events":
            return serve_events(self, self.server.streams.get_events, self.reply)
        if self.path != "/health":
            return self.reply(404, {})
        self.reply(200, {"ready": True, "model": getattr(type(self.server.model), "model_label", "SraVaani-1.0-ONNX-CTC"),
                         "ctc_ws_active": self.server.model.asr.word_spotter is not None,
                         "adaptive_caller": os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on",
                         "mode": "utterance", "languages": list(self.server.model.languages),
                         "language_mode": "acoustic_code_switch", "automatic_turns": True,
                         "endpoint_contexts": CONTEXT_MS,
                         "require_caller_match": os.getenv("SRAVAANI_REQUIRE_CALLER_MATCH") == "on",
                         "channel_layouts": CHANNEL_LAYOUTS,
                         "caller_fusion": (os.getenv("SRAVAANI_CALLER_FUSION", "off")
                                           if os.getenv("SRAVAANI_REQUIRE_CALLER_MATCH") == "on" else "off"),
                         "caller_isolation_available": isolation_available(),
                         "caller_isolation_enabled": ENABLE_CALLER_ISOLATION and isolation_available(),
                         "primary_speaker_guard": all((Path(__file__).parent / "models" / "speech-selection" / path).is_file()
                                                      for path in ("ecapa_tdnn.onnx", "sherpa-onnx-pyannote-segmentation-3-0/model.onnx"))})

    def do_POST(self):
        if not self.authorized():
            return self.reply(403, {"detail": "Local gateway access only"})
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.reply(400, {"detail": "Expected a single content length"})
        url = urlsplit(self.path)
        if url.path == "/stream":
            return self.stream_packet(url)
        if url.path == "/playback-reference":
            return self.playback_reference(url)
        if getattr(getattr(self.server, "streams", None), "strict", False) or os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on":
            return self.reply(403, {"detail": "Use the enrolled caller stream"})
        if url.path != "/transcribe":
            return self.reply(404, {})
        try:
            query = parse_qs(url.query, keep_blank_values=True)
            language = query.get("language", [None])[0]
            field = query.get("field", [None])[0]
            size = int(self.headers.get("Content-Length", "0"))
            if size > 960000:
                return self.reply(413, {"detail": "Audio exceeds 30 seconds"})
            if size < 3200 or size % 2 or language not in (*LANGUAGES, "auto") or field not in (None, "phone", "number", "patient_name"):
                raise ValueError("Invalid language, field or PCM body size")
            if field == "patient_name" and language != "bn":
                raise ValueError("Use language=bn for Bengali patient names")
            if field == "number" and (language == "auto" or size > 96000):
                raise ValueError("Use a specific language and at most three seconds")
            self.connection.settimeout(15)
            pcm = self.rfile.read(size)
            if len(pcm) != size:
                raise ValueError("Incomplete PCM body")
        except (ValueError, TimeoutError):
            return self.reply(400, {"detail": "Expected mono PCM16 at 16000 Hz. For field=number use hi|bn|en and at most 3 seconds."})
        if not self.server.lock.acquire(timeout=2):
            return self.reply(503, {"detail": "ASR busy"})
        try:
            result = transcribe(self.server.model, pcm, language, field)
        except Exception:
            return self.reply(500, {"detail": "ASR inference failed"})
        finally:
            self.server.lock.release()
        self.reply(200, result)

    def stream_packet(self, url):
        try:
            args = parse_qs(url.query)
            setup, = parse_qs(url.query, keep_blank_values=True).get("enroll", ["0"])
            layout, = parse_qs(url.query, keep_blank_values=True).get("channel_layout", ["mono"])
            key = str(UUID(args["id"][0]))
            seq = int(args["seq"][0])
            final = args.get("final", ["0"])[0] == "1"
            field = args.get("field", [None])[0]
            detection = args.get("detect_language", ["1"])[0]
            speaker = args.get("caller_on_speaker", [None])[0]
            call = str(UUID(args["call"][0])) if "call" in args else None
            during_playback = args.get("during_playback", ["0"])[0]
            short = args.get("expecting_short", ["0"])[0]
            endpoint_field = args.get("endpoint_field", [None])[0]
            context = args.get("endpoint_context", [None])[0]
            target = int(args["endpoint_target_ms"][0]) if "endpoint_target_ms" in args else None
            size = int(self.headers["Content-Length"])
            limit = 128000
            if setup == "1":
                limit = 256000 if layout == "mono" else 512000
            if (field not in EXPECTED_FIELDS or detection not in ("0", "1")
                    or layout not in CHANNEL_LAYOUTS
                    or (layout != "mono" and (not call or size % 4))
                    or speaker not in (None, "0", "1", "unknown")
                    or during_playback not in ("0", "1") or short not in ("0", "1")
                    or endpoint_field not in (None, "phone", "whatsapp_number", "address", "patient_name")
                    or (context is not None and context not in CONTEXT_MS)
                    or (target is not None and (context is None or not 200 <= target <= 1500))
                    or setup not in ("0", "1")
                    or (setup == "1" and (not call or seq or final or during_playback == "1"))
                    or seq < 0 or not 0 <= size <= limit or size % 2 or (size == 0) != final):
                raise ValueError
            self.connection.settimeout(10)
            pcm = self.rfile.read(size)
            if len(pcm) != size:
                raise ValueError
        except (ValueError, TypeError, KeyError, TimeoutError):
            return self.reply(400, {"detail": "Invalid stream packet"})
        if not self.server.lock.acquire(timeout=5):
            return self.reply(503, {"detail": "ASR busy"})
        try:
            if setup == "1":
                self.server.streams.enroll(call, pcm, layout)
                return self.reply(200, {"reference_ready": True})
            result = self.server.streams.feed(self.server.model, key, seq, pcm, final, field=field,
                                              detect_language=detection == "1", speaker=speaker, call=call,
                                              during_playback=during_playback == "1", expecting_short=short == "1",
                                              endpoint_field=endpoint_field, channel_layout=layout,
                                              endpoint_context=context, endpoint_target_ms=target)
        except ValueError as exc:
            return self.reply(409, {"detail": str(exc)})
        except Exception:
            self.server.streams.discard(key)
            return self.reply(500, {"detail": "Stream inference failed"})
        finally:
            self.server.lock.release()
        self.reply(200, result)

    def playback_reference(self, url):
        try:
            args = parse_qs(url.query)
            key = str(UUID(args["id"][0]))
            first = int(args["first_sample"][0])
            size = int(self.headers["Content-Length"])
            if first < 0 or size % 2 or not 0 < size <= MAX_REFERENCE_SAMPLES * 2 or first + size // 2 > 30 * RATE:
                raise ValueError
            self.connection.settimeout(10)
            pcm = self.rfile.read(size)
            if len(pcm) != size:
                raise ValueError
        except (ValueError, TypeError, TimeoutError, KeyError, IndexError):
            return self.reply(400, {"detail": "Expected a stream ID, sample offset and mono PCM16 at 16000 Hz"})
        events = self.server.streams.get_events(key)
        if events is None:
            return self.reply(404, {"detail": "Start the audio stream before sending a playback reference"})
        if not events.set_playback_reference(first, pcm):
            return self.reply(409, {"detail": "The playback reference is older than the current reference or the stream has ended"})
        return self.reply(200, {"accepted": True})


class WorkerStreams:
    def __init__(self):
        self.strict = os.getenv("SRAVAANI_TARGET_ONLY") == "on"
        self.adaptive = not self.strict and os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on"
        self.profiles = {}
        self.sessions = {}
        self.callers = {}
        self.pace_by_call = {}
        self.speech_checks = None

    def expire_profiles(self, now):
        for key in list(self.profiles):
            if now - self.profiles[key]["touched"] > 600:
                del self.profiles[key]

    def enroll(self, call, pcm, layout):
        from playback.target_speaker import bounded, enroll, target_guard
        self.expire_profiles(time.monotonic())
        if not self.strict or not call or call in self.profiles or len(self.profiles) >= 32:
            raise ValueError("A fresh caller session is required")
        guard = target_guard(self.speech_checks)
        if not guard.identity.verifier:
            raise ValueError("Missing telephone calibration")
        profile = bounded(self.speech_checks, enroll, self.speech_checks, caller_track(pcm, layout),
                          guard.identity.verifier, timeout=12)
        guard.gate.bind(profile)
        self.pace_by_call.pop(call, None)
        self.profiles[call] = dict(layout=layout, gate=guard.gate, touched=time.monotonic())

    def caller_guard(self, call, during_playback, now):
        if self.strict:
            from playback.target_speaker import target_guard
            previous = self.profiles[call]["gate"]
            guard = target_guard(self.speech_checks, during_playback)
            guard.gate.bind(previous.profile)
            guard.gate.tracks = previous.tracks
            guard.gate.track_offset = previous.track_offset + previous.cursor
            guard.gate.fifo = previous.fifo
            self.profiles[call]["gate"] = guard.gate
            return guard
        if self.speech_checks is None:
            self.speech_checks = SpeechChecks(Path(__file__).resolve().parent / "models" / "speech-selection")
        for key in [key for key, (_, touched) in self.callers.items() if now - touched > 600]:
            del self.callers[key]
        if call not in self.callers and len(self.callers) >= 128:
            expired = min(self.callers, key=lambda key: self.callers[key][1])
            del self.callers[expired]
        identity, _ = self.callers.get(call, (None, None))
        identity = identity or CallerIdentity(isolate_caller=ENABLE_CALLER_ISOLATION and os.getenv("SRAVAANI_ADAPTIVE_CALLER") != "on")
        self.callers[call] = identity, now
        return SpeakerGuard(self.speech_checks, identity, during_playback=during_playback)

    def get_events(self, key):
        session = self.sessions.get(key)
        return session["events"] if session and time.monotonic() - session["touched"] <= 90 else None

    def discard(self, key):
        session = self.sessions.pop(key, None)
        if session:
            session["events"].close()

    def feed(self, model, key, seq, pcm, final, *, field=None, detect_language=True, speaker=None,
             call=None, during_playback=False, expecting_short=False, endpoint_field=None,
             channel_layout="mono", endpoint_context=None, endpoint_target_ms=None):
        if channel_layout != "mono" and not call:
            raise ValueError("Dual-channel capture requires a call ID")
        render = None
        if self.adaptive:
            if not call:
                raise ValueError("Adaptive filtering requires a call ID")
            if channel_layout != "mono":
                render = caller_track(pcm, "caller_right" if channel_layout == "caller_left" else "caller_left")
        pcm = caller_track(pcm, channel_layout)
        now = time.monotonic()
        for expired in [k for k, v in self.sessions.items() if now-v["touched"] > 90]:
            self.discard(expired)
        if self.adaptive:
            if any(k != key and s["call"] == call and s["stream"] for k, s in self.sessions.items()):
                raise ValueError("Only one active capture per caller is allowed")
            if call in self.callers:
                identity, touched = self.callers[call]
                if now-touched <= 600 and getattr(identity, "layout", channel_layout) != channel_layout:
                    raise ValueError("Caller channel changed")
        if self.strict:
            self.expire_profiles(now)
            if not call or call not in self.profiles or self.profiles[call]["layout"] != channel_layout:
                raise ValueError("Set up this caller and channel first")
            if any(k != key and s["call"] == call and s["stream"] for k, s in self.sessions.items()):
                raise ValueError("Caller already streaming")
            self.profiles[call]["touched"] = now
        if key not in self.sessions:
            if len(self.sessions) >= 64:
                finished = [k for k, v in self.sessions.items() if v["stream"] is None]
                if finished:
                    self.discard(min(finished, key=lambda k: self.sessions[k]["touched"]))
            if seq or len(self.sessions) >= 64:
                raise ValueError("Stream expired or capacity reached")
            events = AsrEvents(key, field, senior_voice=detect_language, diagnostics=detect_language)
            stream = getattr(type(model), "stream_class", TurnStream)(model, detect_language=detect_language, field=endpoint_field or field,
                                expecting_short=expecting_short, senior_events=events if detect_language else None,
                                endpoint_context=endpoint_context, endpoint_target_ms=endpoint_target_ms,
                                speaker_guard=self.caller_guard(call, during_playback, now) if call else None)
            if detect_language and stream.previous_turn_language:
                events.language = stream.previous_turn_language
            self.sessions[key] = dict(stream=stream, events=events, layout=channel_layout, call=call,
                                      next=0, size=0, turns=[], spans=[], ms=0, rejected=[])
        s = self.sessions[key]
        if channel_layout != s["layout"] or s["call"] != call:
            raise ValueError("Call ID or channel layout changed during capture")
        s["touched"] = now
        if seq == s["next"]-1 and final == s["final"]:
            return s["last"]
        if seq != s["next"] or s["stream"] is None or s["size"]+len(pcm) > 960000:
            raise ValueError("Invalid stream sequence or size")
        if speaker is not None:
            s["events"].set_speaker_route({"1": True, "0": False, "unknown": None}[speaker], "device_route")
        if self.strict or self.adaptive or call:
            guard = getattr(s["stream"], "speaker_guard", None)
            if guard is not None:
                guard.during_playback = during_playback
        if self.adaptive:
            from playback.render_echo import RenderEcho
            guard.identity.layout = channel_layout
            self.callers[call] = guard.identity, now
            if "echo" not in s:
                s["echo"] = RenderEcho()
            if render is None and pcm:
                reference = s["events"].playback_reference
                if reference:
                    first, audio = reference
                    offset = s["size"] - first*2
                    if offset >= 0 and offset+len(pcm) <= len(audio):
                        render = audio[offset:offset+len(pcm)]
            if pcm:
                guard.echo_controlled = render is not None
                if render is not None:
                    pcm = s["echo"].cancel(pcm, render)
        r = s["stream"].feed(pcm, final)
        if self.adaptive:
            # The gateway consumes text, previews and endpoint_result. Keep
            # provisional captions local to the microphone, never in this API.
            r = verified_output(r)
        if call and detect_language and (r["turns"] or r.get("rejected_turns")):
            from playback.reply_preference import ReplyPreference
            if self.strict:
                policy = self.profiles[call].setdefault("reply_policy", ReplyPreference())
            else:
                identity = s["stream"].speaker_guard.identity
                if not hasattr(identity, "reply_policy"):
                    identity.reply_policy = ReplyPreference()
                policy = identity.reply_policy
            # A rejection or a dedicated digit turn breaks a grammar streak.
            timeline = sorted([*r["turns"], *r.get("rejected_turns", [])],
                              key=lambda turn: turn.get("id", 0))
            for turn in timeline:
                if field in ("phone", "number") or not turn.get("transcript"):
                    policy.previous_cue = None
                else:
                    policy.annotate(turn)
        # Account only for delivered turns, after verification and sequence deduplication.
        if call and any("voice_activity_ms" in turn for turn in r["turns"]):
            for stale in [k for k, (_, touched) in self.pace_by_call.items() if now-touched > 600]:
                del self.pace_by_call[stale]
            if call not in self.pace_by_call and len(self.pace_by_call) >= 128:
                del self.pace_by_call[min(self.pace_by_call, key=lambda k: self.pace_by_call[k][1])]
            totals, _ = self.pace_by_call.get(call, (PaceTotals(), now))
            self.pace_by_call[call] = totals, now
            for turn in r["turns"]:
                totals.add(turn)
        s["events"].publish(r, round((time.monotonic()-now)*1000), len(pcm)/32)
        s["size"] += len(pcm)
        s["spans"].extend(r["committed"])
        s["turns"].extend(r["turns"])
        s["rejected"].extend(r.get("rejected_turns", []))
        s["ms"] += (time.monotonic()-now)*1000
        if final:
            result = final_result(s["spans"], s["turns"], s["size"], now,
                                  detect_language=r["language_detection_enabled"])
            result["speech_detected"] = bool(s["turns"]) if self.adaptive else s["stream"].heard_speech
            if s["rejected"] and not s["turns"]:
                result["speaker"] = s["rejected"][0]["speaker"]
            result["elapsed_ms"] = round(s["ms"])
            s["stream"] = None
            s["events"].finish()
        else:
            result = {"text": " ".join(span["text"] for span in s["spans"]+r["partial"]),
                      "live_route": r["live_route"] or (s["turns"][-1] if s["turns"] else None),
                      "endpointing": "speech_pause", "samples_to_endpoint": r.get("samples_to_endpoint")}
            result["interruption"] = int(r.get("interruption") == 1)
            if result["interruption"]:
                result["verified_interruption"] = True
            if s["turns"] and r["live_route"] is None:
                # Everything through this packet has been checked by the ASR.
                # The gateway can close on this boundary even under steady noise.
                result["last_speech_s"] = s["turns"][-1]["last_speech_s"]
                result["endpoint_s"] = s["turns"][-1]["endpoint_s"]
                result["endpoint_result"] = final_result(s["spans"], s["turns"], s["size"], now,
                                                         detect_language=r["language_detection_enabled"])
                result["endpoint_result"]["elapsed_ms"] = round(s["ms"])
            elif s["rejected"] and not s["turns"] and r["live_route"] is None:
                rejected = s["rejected"][0]
                result.update(last_speech_s=rejected["last_speech_s"], endpoint_s=rejected["endpoint_s"],
                              endpoint_result={"text": "", "elapsed_ms": round(s["ms"]), "speech_detected": False,
                                               "interruption": 0,
                                               "speaker": rejected["speaker"]})
        result["silence"] = r["silence"]
        result["language_detection_enabled"] = r["language_detection_enabled"]
        if "caller_isolation" in r:
            result["caller_isolation"] = r["caller_isolation"]
        if channel_layout != "mono":
            result["channel_layout"] = channel_layout
        s.update(next=seq+1, last=result, final=final)
        return result


def warm_final_models():
    """Load enabled local decoders before the first caller can enter the queue."""
    if os.getenv("SRAVAANI_PREWARM", "1") == "0":
        return
    if (os.getenv("SRAVAANI_BENGALI_PRECISION", "1") != "0"
            or "precision" in (os.getenv("SRAVAANI_HI_FINAL"), os.getenv("SRAVAANI_EN_FINAL"))):
        from playback.bengali_final import prepare
        prepare()
    from playback.final_reading import english_model, english_verifier_available
    if os.getenv("SRAVAANI_EN_FINAL") == "whisper" or english_verifier_available():
        try:
            english_model()
        except Exception:
            import logging
            logging.exception("English final model unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8104)
    args = parser.parse_args()
    if os.getenv("SRAVAANI_TARGET_ONLY") == "on":
        os.environ.update(SRAVAANI_ADAPTIVE_CALLER="off", SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="trained",
                          SRAVAANI_SEGMENT_GATE="on", SRAVAANI_ATTRIBUTED_ASR="off", SRAVAANI_FIRST_REPLY="off")
        from playback.speaker_tracks import networks
        from playback.caller_isolation import warm_isolation
        networks()
        warm_isolation().result()
    elif os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on":
        os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="trained",
                          SRAVAANI_SEGMENT_GATE="on", SRAVAANI_FIRST_REPLY="on", SRAVAANI_ATTRIBUTED_ASR="off")
    from prepare_tdt15 import use_tdt, ensure
    if use_tdt():
        ensure('sravaani15')
        from tdt15.adapter import Model15
        model = Model15()
    else:
        model = TurnModel()
        warm_final_models()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        server.lock = threading.Lock()
        server.streams = WorkerStreams()
        directory = Path(__file__).resolve().parent / "models" / "speech-selection"
        if os.getenv("SRAVAANI_PREWARM", "1") != "0" and (directory / "ecapa_tdnn.onnx").is_file():
            server.streams.speech_checks = SpeechChecks(directory)
            server.streams.speech_checks.load_models()
        if os.getenv("SRAVAANI_REQUIRE_CALLER_MATCH") == "on" and os.getenv("SRAVAANI_CALLER_FUSION", "off") != "off":
            if os.environ["SRAVAANI_CALLER_FUSION"] not in ("telephone", "trained"):
                raise ValueError("Unknown SRAVAANI_CALLER_FUSION setting")
            server.streams.speech_checks = server.streams.speech_checks or SpeechChecks(directory)
            server.streams.speech_checks.load_models()
        server.authority = f"127.0.0.1:{args.port}"
        print("Ready at http://" + server.authority, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
