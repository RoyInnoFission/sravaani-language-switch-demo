"""Serve the player and its SraVaani microphone endpoint on this laptop."""
import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import secrets
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import webbrowser

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))
PLAYER = HERE.parent / "Language switch player.html"
PORT = 17863
APP = "sravaani-microphone-v1"


class ClientError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.draft_lock = threading.Lock()
        self.draft_state_lock = threading.Lock()
        self.strict = os.getenv("SRAVAANI_TARGET_ONLY") == "on"
        self.adaptive = not self.strict and os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on"
        self.receipts = {}
        self.dialogues = {}
        self.dialogue_lock = threading.Lock()
        self.model = None
        self.speech_checks = self.voice_check = None
        self.asr_events = None
        self.finished_events = deque(maxlen=4)
        self.last_use = 0
        self.clear()

    def authorize(self, turn):
        decision = turn.get("speaker") or {}
        verified = decision.get("voice_match") and decision.get("reference_ready")
        if not (decision.get("accepted") and verified and turn.get("transcript")):
            return
        if len(self.receipts) >= 32:
            del self.receipts[next(iter(self.receipts))]
        token = secrets.token_urlsafe()
        self.receipts[token] = time.monotonic(), turn.copy()
        turn["receipt"] = token

    def dialogue(self, owner, seq, payload):
        from playback.reply_preference import ReplyPreference
        from tdt15.pace import speed_fields
        from playback.interruption import signal_fields
        from playback.turn_routing import decide

        if not isinstance(payload, dict):
            raise ClientError(400, "Expected a completed turn.")
        text = payload.get("text")
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 32000:
            raise ClientError(400, "Supply a completed turn.")
        supplied = payload.get("route")
        if supplied is not None and not isinstance(supplied, dict):
            raise ClientError(400, "Invalid turn language evidence.")
        if self.strict or self.adaptive:
            token = (supplied or {}).get("receipt")
            with self.lock:
                entry = self.receipts.get(token) if isinstance(token, str) else None
                if not entry or time.monotonic()-entry[0] > 120 or entry[1]["transcript"] != text:
                    raise ClientError(403, "An accepted microphone turn is required.")
                _, supplied = self.receipts.pop(token)
        route = decide([{"text": text}])
        if supplied:
            route.update(speed_fields(supplied))
            route.update(signal_fields(supplied))
            # A text-only recount cannot undo a duration or audio veto.
            if supplied.get("decisive") is False:
                route["decisive"] = False
                if supplied.get("switch_reason") in ("audio_conflict", "phonetic_conflict", "insufficient_words"):
                    route["switch_reason"] = supplied["switch_reason"]
                elif route["switch_reason"] == "supported":
                    route["switch_reason"] = "audio_conflict"
            for key in ("acoustic_language", "language"):
                if supplied.get(key) in ("en", "bn", "hi"):
                    route[key] = supplied[key]
        with self.dialogue_lock:
            now = time.monotonic()
            self.dialogues = {k: v for k, v in self.dialogues.items() if now-v["time"] < 3600}
            if owner not in self.dialogues:
                if seq != 0 or len(self.dialogues) >= 64:
                    raise ClientError(409, "Start a new conversation.")
                self.dialogues[owner] = dict(state=ReplyPreference(), language="en", seq=-1, time=now, history=[])
            session = self.dialogues[owner]
            if seq == session["seq"]:
                return session["last"]
            if seq != session["seq"]+1:
                raise ClientError(409, "Turn sequence interrupted.")
            from copy import copy
            state = copy(session["state"])
            # Only server-issued, single-use microphone receipts prove identity.
            verified = self.strict or self.adaptive
            if verified:
                route["speech_ms"] = supplied.get("speech_ms", 0)
                turn_id = supplied.get("id")
                if session.get("turn_id") is not None and turn_id != session["turn_id"] + 1:
                    state.previous_cue = None
            action, content, lang, evidence = state.accept(
                text, route, session["language"], verified=verified,
                guarded=verified or "id" in (supplied or {}),
                recovered=(supplied or {}).get("recovered_command") if verified else None)
            name = supplied.get("bengali_name") if verified else None
            if name and name.get("clarify") and action == "answer" and content == text:
                action, content, lang = "clarify", name["clarify"], "bn"
                state.previous_cue = None
            preview = payload.get("preview_only") is True
            reply = None if preview and action == "answer" else content
            if action == "answer":
                mix = state.language_mix(evidence, lang)
            elif preview:
                # Show the command's words without changing the last substantive request.
                mix = copy(state).language_mix(route, lang)
            if action == "answer" and not preview:
                from playback.appointment_preview import INSTRUCTION, SCHEMA, render
                context = json.dumps({"current_turn_asr": mix}, separators=(",", ":"))
                messages = [{"role": "system", "content": INSTRUCTION + " Reply language: " + lang + "\n" + context},
                            *session["history"][-6:], {"role": "user", "content": content}]
                body = json.dumps(dict(model="player-local", messages=messages, temperature=0, max_tokens=128,
                                       response_format={"type": "json_schema", "json_schema": {
                                           "name": "appointment", "schema": SCHEMA}})).encode()
                try:
                    req = Request("http://127.0.0.1:17866/v1/chat/completions", data=body,
                                  headers={"Content-Type": "application/json"})
                    with urlopen(req, timeout=120) as response:
                        plan = json.loads(json.load(response)["choices"][0]["message"]["content"])
                    reply = render(plan, content, lang)
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    raise ClientError(503, "Local reply model unavailable. Retry this turn when the model is ready.") from exc
                session["history"] = [*session["history"][-4:], messages[-1], {"role": "assistant", "content": reply}]
            result = dict(action=action, language=lang, content=content, reply=reply, evidence=evidence)
            if action == "answer" or preview:
                result["current_turn_asr"] = mix
            if verified:
                session["turn_id"] = turn_id
            session.update(state=state, language=session["language"] if action == "clarify" else lang,
                           seq=seq, time=now, last=result)
            return result

    def clear(self):
        if self.asr_events:
            if self.asr_events.finishing:
                # The microphone can be released before the last async update.
                self.finished_events.append(self.asr_events)
            else:
                self.asr_events.close()
            self.asr_events = None
        if self.voice_check:
            self.voice_check.close()
            self.voice_check = None
        with self.draft_state_lock:
            self.draft = self.draft_last = None
            self.draft_seq = 0
            self.owner = None
        self.stream = None
        self.sequence = 0
        self.last = None
        self.touched = 0
        self.playback_seen = False

    def draft_request(self, action, owner, seq, data, offset=None):
        # Independent of the turn lock, speaker workers, receipts and events.
        with self.draft_lock:
            draft = self.draft
            if not owner or owner != self.owner or draft is None or time.monotonic()-self.touched > 90:
                raise ClientError(409, "No active microphone draft.")
            if self.draft_last and self.draft_last[:2] == (seq, action):
                return self.draft_last[2]
            if self.draft_seq < 0 or seq < self.draft_seq or (offset is None and seq != self.draft_seq):
                raise ClientError(409, "Draft sequence interrupted.")
            final = action == "draft-end"
            active = draft
            if offset is not None:
                from playback.direct_caption import Draft
                expected = draft.base+len(draft.pcm)//2
                if not expected <= offset < 2**48:
                    raise ClientError(409, "Invalid draft position.")
                # Stage changes privately so a failed inference cannot append
                # the same packet twice. A gap must not shift future words.
                active = getattr(self, "draft_factory", Draft)(draft.asr)
                active.base = offset
                if offset == expected:
                    active.base = draft.base
                    active.pcm = draft.pcm.copy()
            result = dict(active.feed(data, final), revision=seq)
            with self.draft_state_lock:
                if self.draft is not draft or self.owner != owner:
                    raise ClientError(409, "Microphone session changed.")
                self.draft = active
                self.draft_last = (seq, action, result)
                self.draft_seq = -1 if final else seq+1
            return result

    def request(self, action, owner, seq, data, lang, observe=False, detect_language=True,
                speaker_test=None, guard=False, browser_preview=False, during_playback=False,
                isolate_caller=False, endpoint_context=None, draft_offset=None, retention=False):
        if action in ("draft", "draft-end"):
            return self.draft_request(action, owner, seq, data, draft_offset)
        if action == "speech-check":
            check = self.voice_check
            return {"checks": check.snapshot() if check and check.owner == owner else []}
        from playback.turn_routing import TurnModel, TurnStream
        from playback.retention import Ledger
        from playback.turn_endpoint import CONTEXT_MS
        from playback.microphone_stream import MicrophoneStream
        if endpoint_context is not None and endpoint_context not in CONTEXT_MS:
            raise ClientError(400, "Unknown reply type.")

        with self.lock:
            self.last_use = time.monotonic()
            if self.owner and time.monotonic() - self.touched > 90:
                self.clear()
            if action == "prepare":
                if self.model is None:
                    self.model = getattr(self, "model_factory", TurnModel)()
                return {"ready": True}
            if action == "start":
                if (self.strict or self.adaptive) and (lang not in (None, "auto") or not guard or not detect_language or isolate_caller):
                    raise ClientError(400, "Use caller filtering with language tracking.")
                if lang not in (None, "auto", "hi", "bn", "en"):
                    raise ClientError(400, "Unsupported microphone language.")
                if speaker_test not in (None, "on", "off"):
                    raise ClientError(400, "Select a supported loudspeaker test input.")
                if self.stream and owner != self.owner:
                    raise ClientError(409, "A microphone session is open in another player window.")
                if self.owner != owner:
                    if self.model is None:
                        self.model = getattr(self, "model_factory", TurnModel)()
                    self.clear()
                    self.receipts.clear()
                    speaker_guard = None
                    if (observe or guard) and lang in (None, "auto"):
                        from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks, VoiceSession
                        if self.speech_checks is None:
                            self.speech_checks = SpeechChecks(HERE.parent / "models" / "speech-selection")
                        if self.strict:
                            from playback.target_speaker import target_guard
                            speaker_guard = target_guard(self.speech_checks)
                        elif guard:
                            speaker_guard = SpeakerGuard(self.speech_checks, CallerIdentity(isolate_caller=isolate_caller))
                        else:
                            self.voice_check = VoiceSession(owner, self.speech_checks)
                    if lang in (None, "auto"):
                        from playback.asr_events import AsrEvents
                        self.asr_events = AsrEvents(owner, senior_voice=detect_language,
                                                    diagnostics=detect_language, speaker_observer=self.voice_check)
                        if speaker_test is not None:
                            self.asr_events.set_speaker_route(speaker_test == "on", "manual_test", live=True)
                        else:
                            self.asr_events.monitor_android_route()
                        self.stream = getattr(type(self.model), "stream_class", TurnStream)(self.model, self.voice_check, detect_language=detect_language,
                                                 senior_events=self.asr_events if detect_language else None,
                                                 speaker_guard=speaker_guard, browser_preview=browser_preview,
                                                 endpoint_context=endpoint_context)
                        if retention:
                            self.stream.audit = Ledger()
                    else:
                        self.stream = MicrophoneStream(self.model, lang)
                    if (browser_preview and guard and self.adaptive and
                            (os.getenv("SRAVAANI_CALLER_FOCUS") == "on" or os.getenv("SRAVAANI_CLASSIC_MIC") == "on")):
                        from playback.direct_caption import Draft
                        self.draft = getattr(self, "draft_factory", Draft)(self.model.asr)
                    self.owner = owner
                self.touched = time.monotonic()
                return {"ready": True, "setup_required": self.strict, "events_url": f"/api/events?id={owner}" if self.asr_events else None}
            if not self.owner or self.owner != owner:
                raise ClientError(409, "This session has ended. Start the microphone again.")
            self.touched = time.monotonic()
            if action == "release":
                self.clear()
                return {}
            audit = getattr(self.stream, "audit", None)
            if not isinstance(audit, Ledger):
                audit = None
            if self.last and (seq, action) == self.last[:2]:
                if audit:
                    audit.duplicates += 1
                    return {**self.last[2], "retention": {**self.last[2]["retention"],
                                                         "duplicates": audit.duplicates}}
                return self.last[2]
            if not self.stream or seq != self.sequence:
                if audit and seq > self.sequence:
                    audit.gaps += seq-self.sequence
                raise ClientError(409, "The audio sequence was interrupted. Start a new session.")
            if action == "enroll":
                if not self.strict or seq or during_playback or self.stream.speaker_guard.gate.profile:
                    raise ClientError(409, "Start a fresh caller setup.")
                from playback.target_speaker import bounded, enroll
                try:
                    profile = bounded(self.speech_checks, enroll, self.speech_checks, data, timeout=12)
                    self.stream.speaker_guard.gate.bind(profile)
                except ValueError as exc:
                    raise ClientError(422, str(exc)) from exc
                except (RuntimeError, TimeoutError) as exc:
                    raise ClientError(503, "Voice setup unavailable. Try again.") from exc
                return {"reference_ready": True}
            if self.strict and not self.stream.speaker_guard.gate.profile:
                raise ClientError(409, "Complete voice setup first.")
            try:
                if endpoint_context and isinstance(self.stream, TurnStream) and not self.stream.open_turn:
                    self.stream.set_context(endpoint_context)
                speaker_guard = getattr(self.stream, "speaker_guard", None)
                if speaker_guard:
                    self.playback_seen = during_playback if (self.strict or self.adaptive) else self.playback_seen or during_playback
                    speaker_guard.during_playback = self.playback_seen
                started = time.perf_counter()
                result = self.stream.feed(data, final=action == "finish")
                if self.strict or self.adaptive:
                    for turn in result.get("turns", []):
                        self.authorize(turn)
                if not getattr(self.stream, "open_turn", False) or result.get("turns") or result.get("rejected_turns"):
                    self.playback_seen = during_playback
                if self.asr_events:
                    self.asr_events.publish(result, round((time.perf_counter()-started)*1000), len(data)/32)
                if self.draft is not None and speaker_guard:
                    from playback.direct_caption import classic_exclusions, excluded_spans
                    gate = speaker_guard.gate
                    blocked = (classic_exclusions(gate) if os.getenv("SRAVAANI_CLASSIC_MIC") == "on"
                               else excluded_spans(gate.spans))
                    result = dict(result, draft_exclusions=blocked)
                    if getattr(gate, "classic_browser", False):
                        result["alternate_ranges"] = list(gate.corroborated_others)
                    if action == "finish":
                        result["focus_spans"] = list(speaker_guard.gate.spans)
                if audit:
                    result = {**result, "retention": {**audit.snapshot(),
                              "ms": round((time.perf_counter()-started)*1000, 1)}}
            except Exception:
                self.clear()
                raise
            self.sequence += 1
            self.last = (seq, action, result)
            if action == "finish":
                self.stream = None
                if self.asr_events:
                    self.asr_events.finish()
            self.touched = time.monotonic()
            return result

    def get_events(self, owner):
        events = self.asr_events
        if events and events.stream_id == owner:
            return events
        return next((item for item in reversed(self.finished_events.copy())
                     if item.stream_id == owner and time.monotonic() - item.touched <= 90), None)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False

    def service_actions(self):
        if self.engine.lock.acquire(blocking=False):
            try:
                if self.engine.owner and time.monotonic() - self.engine.touched > 90:
                    self.engine.clear()
                if self.engine.stream is None and time.monotonic() - self.engine.last_use > 300:
                    self.engine.model = None
            finally:
                self.engine.lock.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "microphone=(self)")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, code, value):
        self.send_data(code, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def valid_host(self):
        return self.headers.get("Host") == self.server.authority

    def do_GET(self):
        if not self.valid_host():
            return self.send_json(403, {"error": "Use the local player address."})
        if self.path == "/health":
            return self.send_json(200, {"app": APP,
                                        "classic": os.getenv("SRAVAANI_CLASSIC_MIC") == "on",
                                        "focus": os.getenv("SRAVAANI_CALLER_FOCUS") == "on",
                                        "match_language": os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on",
                                        "smart_turn": getattr(self.server.engine.model, "completion_model", None) is not None, "adaptive_caller": self.server.engine.adaptive,
                                        "setup_required": self.server.engine.strict,
                                        "sepformer_ready": getattr(self.server.engine, "sepformer_ready", False)})
        if urlsplit(self.path).path == "/api/events":
            if self.headers.get("Origin") not in (None, "http://" + self.server.authority):
                return self.send_json(403, {"error": "Open the microphone in the local player."})
            from playback.asr_events import serve_events
            return serve_events(self, self.server.engine.get_events, self.send_json)
        if self.path == "/":
            return self.send_data(200, PLAYER.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/mic-worklet.js":
            return self.send_data(200, (HERE / "mic-worklet.js").read_bytes(), "text/javascript; charset=utf-8")
        self.send_json(404, {})

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") != "http://" + self.server.authority:
            return self.send_json(403, {"error": "Open the microphone in the local player."})
        if self.path not in {"/api/enroll", "/api/prepare", "/api/start", "/api/audio", "/api/finish", "/api/release",
                             "/api/dialogue", "/api/speech-check", "/api/draft", "/api/draft-end"}:
            return self.send_json(404, {})
        action = self.path.rsplit("/", 1)[-1]
        try:
            owner = self.headers.get("X-Stream-Id", "")
            if not re.fullmatch(r"[a-f0-9-]{36}", owner):
                raise ClientError(400, "Missing session identifier.")
            size = int(self.headers.get("Content-Length", "-1"))
            seq = int(self.headers.get("X-Sequence", "0"))
            if action == "dialogue":
                if not 0 < size <= 128000:
                    raise ClientError(400, "Invalid dialogue request.")
                self.connection.settimeout(15)
                payload = json.loads(self.rfile.read(size))
                return self.send_json(200, self.server.engine.dialogue(owner, seq, payload))
            if action in ("draft", "draft-end") and size > 61440:
                raise ClientError(400, "Draft packet too long.")
            if not 0 <= size <= (256000 if action == "enroll" else 128000) or size % 2 or (action not in ("audio", "enroll", "draft", "draft-end") and size):
                raise ClientError(400, "Invalid audio chunk.")
            self.connection.settimeout(15)
            data = self.rfile.read(size)
            if len(data) != size:
                raise ClientError(400, "Audio chunk was incomplete.")
            result = self.server.engine.request(action, owner, seq, data, self.headers.get("X-Language"),
                                                draft_offset=int(self.headers["X-Draft-Offset"]) if "X-Draft-Offset" in self.headers else None,
                                                retention=self.headers.get("X-Retention") == "on",
                                                observe=self.headers.get("X-Speech-Check") == "observe",
                                                guard=self.headers.get("X-Speech-Check") == "guard",
                                                browser_preview=self.headers.get("X-Live-Preview") == "on",
                                                endpoint_context=self.headers.get("X-Endpoint-Context"),
                                                during_playback=self.headers.get("X-During-Playback") == "on",
                                                isolate_caller=self.headers.get("X-Caller-Isolation") == "on",
                                                detect_language=self.headers.get("X-Language-Detection") != "off",
                                                speaker_test=self.headers.get("X-Speaker-Test") if action == "start" else None)
        except ClientError as error:
            return self.send_json(error.status, {"error": str(error)})
        except (ValueError, TimeoutError):
            return self.send_json(400, {"error": "Invalid or incomplete microphone request."})
        except Exception as error:
            return self.send_json(500, {"error": "Local SraVaani processing failed: " + str(error)})
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    authority = f"127.0.0.1:{PORT}"
    url = "http://" + authority + "/"
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        with urlopen(url + "health", timeout=3) as response:
            if json.load(response).get("app") != APP:
                raise RuntimeError("The microphone port is already in use.")
        if args.open:
            webbrowser.open(url + "#microphone")
        return
    with server:
        from build import build
        build()
        server.authority = authority
        server.engine = Engine()
        if args.open:
            threading.Timer(0.3, lambda: webbrowser.open(url + "#microphone")).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
