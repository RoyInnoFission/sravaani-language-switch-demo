"""The local SSE contract for streaming SraVaani output."""
from collections import deque
from functools import lru_cache
import json
from pathlib import Path
import re
from threading import Condition
import time
import unicodedata
from urllib.parse import parse_qs, urlsplit
from uuid import UUID

from playback.raw_ctc import combine_raw_ctc
from tdt15.pace import speed_fields
from playback.interruption import signal_fields
from playback.roman_bangla import join_roman_bangla

LANGUAGES = {"bn", "hi", "en"}
EXPECTED_FIELDS = {None, "caller_name", "doctor_name", "phone", "confirmation"}
MAX_REFERENCE_SAMPLES = 6 * 16000
INTRO = re.compile(r"^(?:my name is|আমার নাম(?: হলো| হচ্ছে)?|मेरा नाम)\s+(.+)$", re.IGNORECASE)
NAME_TAIL = re.compile(r"\s+(?:and|but|এবং|আর|কিন্তু|है|और|लेकिन)(?:\s|$)", re.IGNORECASE)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@lru_cache(maxsize=1)
def doctor_directory():
    path = Path(__file__).resolve().parents[1] / "assets" / "doctor-names.json"
    records = json.loads(path.read_text(encoding="utf8"))["doctors"]
    aliases = {}
    for row in records:
        for alias in (row["name"], *row["aliases"]):
            aliases.setdefault(normalized(alias), set()).add(row["name"])
    return {alias: next(iter(names)) for alias, names in aliases.items() if len(names) == 1}


def names_for(text, context_terms, field):
    intro = INTRO.match(text.strip())
    caller = intro[1] if intro else text if field == "caller_name" else None
    names = []
    caller_surface = None
    if caller:
        caller = re.split(r"[.!?।,;]", caller, maxsplit=1)[0]
        caller = NAME_TAIL.split(caller, maxsplit=1)[0].strip()
        if 1 <= len(caller.split()) <= 5 and all(
            ch.isalpha() or ch.isspace() or ch in "-'’" or unicodedata.category(ch).startswith("M")
            for ch in caller
        ) and any(ch.isalpha() for ch in caller):
            # A doctor-list hit and the caller can have the same name.
            caller_surface = normalized(caller)
            names.append({"kind": "caller_candidate", "name": caller,
                          "source": "self_introduction" if intro else "expected_field"})
    directory = doctor_directory() if context_terms else {}
    doctors = set()
    for term in context_terms:
        surface = normalized(term)
        doctor = directory.get(surface)
        if doctor and surface != caller_surface and doctor not in doctors:
            doctors.add(doctor)
            names.append({"kind": "doctor_candidate", "name": doctor,
                          "spoken_form": term, "source": "nemo_ctc_ws"})
    return names


class AsrEvents:
    def __init__(self, stream_id, field=None, *, senior_voice=False, diagnostics=False, speaker_observer=None):
        self.stream_id = stream_id
        self.field = field
        self.condition = Condition()
        self.events = deque(maxlen=128)
        self.next_id = 1
        self.closed = False
        self.finishing = False
        self.partial = ("", None, None)
        self.turn_id = 1
        self.language = None
        self.processing_ms = 0
        self.input_audio_ms = 0
        self.touched = time.monotonic()
        self.senior_evidence = None
        if senior_voice:
            from playback.senior_voice import SeniorEvidence
            self.senior_evidence = SeniorEvidence()
        self.senior_inputs = {}
        self.senior_pending = deque()
        self.diagnostics = diagnostics
        self.speaker_observer = speaker_observer
        self.speaker_route = (None, None)
        self.route_monitor = None
        self.playback_reference = None

    def speaker_route_payload(self):
        value, source = self.speaker_route
        return {"caller_loudspeaker": {True: "On", False: "Off", None: "Unknown"}[value],
                "caller_on_speaker": value, "caller_on_speaker_source": source if value is not None else None}

    def set_speaker_route(self, value, source, *, live=False):
        with self.condition:
            if self.finishing or self.closed:
                return
            self.speaker_route = (value, source)
            if live:
                self.append("asr_metadata", {"schema_version": 1, "stream_id": self.stream_id,
                                             "turn_id": None, "scope": "caller_route",
                                             **self.speaker_route_payload()})
                self.condition.notify_all()

    def monitor_android_route(self):
        from playback.caller_loudspeaker import AndroidRouteMonitor

        self.set_speaker_route(None, None, live=True)
        self.route_monitor = AndroidRouteMonitor(
            lambda value: self.set_speaker_route(value, "android_usb", live=True))

    def stage_senior(self, turn_id, estimate, first_sample=None):
        self.senior_inputs[turn_id] = estimate, first_sample

    def set_playback_reference(self, first_sample, pcm):
        with self.condition:
            previous = self.playback_reference
            if self.finishing or self.closed or (previous and previous[0] > first_sample):
                return False
            self.playback_reference = first_sample, pcm
            return True

    def append(self, event, payload):
        self.events.append((self.next_id, event, payload))
        self.next_id += 1

    def senior_payload(self, status, score=None, voiced_seconds=None):
        return {"status": status, "senior_hint": True if self.senior_evidence.senior else None,
                "score": score, "voiced_seconds": voiced_seconds,
                "source": "acoustic_heuristic"}

    def senior_completed(self, _future):
        # Futures are read only after completion. Preserve turn order even if
        # a job completed before its transcript was published.
        with self.condition:
            if self.closed:
                return
            while self.senior_pending and self.senior_pending[0][0].done():
                future, initial = self.senior_pending.popleft()
                detected_age = None
                diagnostics = None
                try:
                    estimate = future.result()
                except Exception:
                    result = self.senior_payload("unavailable")
                else:
                    self.senior_evidence.add(estimate)
                    detected_age = estimate.age_range
                    diagnostics = estimate.diagnostics
                    result = (self.senior_payload("evaluated", round(estimate.score, 3),
                                                  estimate.features["voiced_seconds"])
                              if estimate.sufficient else self.senior_payload("insufficient_speech"))
                update = {**initial, "metadata_revision": 2,
                          "detected_age": detected_age, "senior_voice": result}
                if diagnostics:
                    echo = diagnostics["playback_echo"]
                    names = list(initial["names"])
                    present = {normalized(candidate["name"]) for candidate in names}
                    names.extend(candidate for candidate in diagnostics["doctor_candidates"]
                                 if normalized(candidate["name"]) not in present)
                    input_quality = {**diagnostics["input_quality"], "observed_overlap_pct": None}
                    if self.speaker_observer:
                        report = next((row for row in reversed(self.speaker_observer.snapshot())
                                       if row["turn"] == initial["turn_id"]), None)
                        if report and report.get("overlap") is not None:
                            input_quality["observed_overlap_pct"] = round(100 * report["overlap"], 1)
                            if report["status"] == "overlap":
                                input_quality["issues"] = [*input_quality.get("issues", []), "crosstalk"]
                    update.update(names=names, name_detected=bool(names), playback_echo=echo,
                                  playback_echo_detected=echo["detected"],
                                  transcript_quality=diagnostics["transcript_quality"],
                                  audio_quality={**initial["audio_quality"], "input_quality": input_quality})
                elif self.diagnostics:
                    update["audio_quality"] = {**initial["audio_quality"], "input_quality": {"status": "unavailable"}}
                self.append("asr_metadata", update)
            if self.finishing and not self.senior_pending:
                self.closed = True
            self.condition.notify_all()

    @staticmethod
    def endpoint_info(turn):
        last, endpoint = turn.get("last_speech_s"), turn.get("endpoint_s")
        gap = None
        if last is not None and endpoint is not None and endpoint >= last:
            gap = round((endpoint - last) * 1000)
        received = turn.get("processed_through_s")
        extra = None
        if received is not None and endpoint is not None and received >= endpoint:
            extra = round((received - endpoint) * 1000)
        return {"last_speech_s": last, "endpoint_s": endpoint, "reason": turn.get("reason"),
                "audio_after_speech_ms": gap, "clock": "input_audio",
                "received_through_s": received, "audio_beyond_endpoint_ms": extra,
                **({"pause_policy": turn["pause_policy"]} if turn.get("pause_policy") else {}),
                **({"speech_wpm": turn["speech_wpm"]} if turn.get("speech_wpm") else {})}

    def publish(self, result, processing_ms, audio_ms):
        self.touched = time.monotonic()
        self.processing_ms += processing_ms
        self.input_audio_ms += audio_ms
        turns = result.get("turns", [])
        turns_by_id = {turn["id"]: turn for turn in turns} if self.diagnostics else {}
        pending = []
        for turn in turns:
            self.turn_id = turn["id"]
            transcript = self.transcript(turn["transcript"], final=True, raw_ctc=turn.get("raw_ctc"),
                                         roman_bangla=turn.get("roman_bangla"))
            transcript.update(signal_fields(turn))
            pending.append(("transcription", transcript))
            speed = ((self.processing_ms, self.input_audio_ms)
                     if len(turns) == 1 and not result.get("rejected_turns") else (None, None))
            pending.append(("asr_metadata", self.metadata(turn, *speed)))
            self.turn_id += 1
            self.partial = ("", None, None)
        rejected = result.get("rejected_turns", [])
        for drop in rejected:
            pending.append(("asr_metadata", {"schema_version": 1, "stream_id": self.stream_id,
                                              "turn_id": drop["id"], "speaker": drop["speaker"],
                                              **self.speaker_route_payload(),
                                              "language_detection_enabled": result.get("language_detection_enabled", True),
                                              "accepted": False, "interruption": 0, "end_of_turn": self.endpoint_info(drop)}))
        if rejected:
            self.turn_id = max(self.turn_id, rejected[-1]["id"] + 1)
            pending.sort(key=lambda event: event[1]["turn_id"])
        if turns or rejected:
            self.processing_ms = 0
            self.input_audio_ms = 0
        spans = result.get("partial", [])
        partial = (" ".join(span["text"] for span in spans), combine_raw_ctc(spans), join_roman_bangla(spans))
        if partial != self.partial:
            text, raw_ctc, roman_bangla = partial
            pending.append(("transcription", self.transcript(text, final=False, raw_ctc=raw_ctc,
                                                              roman_bangla=roman_bangla)))
            self.partial = partial
        if pending:
            clips = []
            with self.condition:
                for event, payload in pending:
                    if event == "asr_metadata" and payload.get("speaker", {}).get("accepted", True) and self.senior_evidence is not None:
                        probe, first_sample = self.senior_inputs.pop(payload["turn_id"], ("insufficient_speech", None))
                        payload["metadata_revision"] = 1
                        status = probe if isinstance(probe, str) else "pending"
                        payload["senior_voice"] = self.senior_payload(status)
                        if status == "pending" or self.diagnostics:
                            context = None
                            if self.diagnostics:
                                turn = turns_by_id[payload["turn_id"]]
                                context = (turn["transcript"], (turn.get("raw_ctc") or {}).get("text"),
                                           turn.get("speech_ms"), self.field, first_sample, self.playback_reference)
                            clips.append((probe, payload, context))
                    self.append(event, payload)
                self.condition.notify_all()
            if clips:
                self.schedule_senior(clips)

    def schedule_senior(self, clips):
        from playback.senior_voice import start_estimate

        for audio, initial, context in clips:
            future = start_estimate(audio) if context is None else start_estimate(audio, context)
            with self.condition:
                if isinstance(future, str):
                    update = {**initial, "metadata_revision": 2, "senior_voice": self.senior_payload(future)}
                    if self.diagnostics:
                        update["audio_quality"] = {**initial["audio_quality"], "input_quality": {"status": future}}
                    self.append("asr_metadata", update)
                    self.condition.notify_all()
                    continue
                self.senior_pending.append((future, initial))
            future.add_done_callback(self.senior_completed)

    def transcript(self, text, final, raw_ctc=None, roman_bangla=None):
        return {"schema_version": 1, "stream_id": self.stream_id, "turn_id": self.turn_id,
                "text": text, "final": final, "raw_ctc": raw_ctc, "roman_bangla": roman_bangla}

    def metadata(self, turn, processing_ms, input_audio_ms):
        language = turn.get("language")
        language = language if language in LANGUAGES else None
        previous_language = self.language
        if language and (turn.get("decisive") or previous_language is None):
            self.language = language
        terms = turn.get("context_terms", [])
        names = names_for(turn["transcript"], terms, self.field)
        return {
            "schema_version": 1, "stream_id": self.stream_id, "turn_id": self.turn_id,
            "language_detection_enabled": turn.get("language_detection_enabled", True),
            "language_changed": bool(previous_language and self.language != previous_language),
            "previous_language": previous_language,
            "language": self.language, "language_mix_pct": turn.get("percent"),
            "total_words": turn.get("words"), "word_counts": turn.get("counts"),
            **{k: turn[k] for k in ("switch_reason", "switch_candidate", "switch_words", "switch_min_words")
               if k in turn},
            "detected_age": None, "name_detected": bool(names), "names": names,
            **self.speaker_route_payload(),
            "playback_echo_detected": None,
            "context_terms": terms,
            "silence": turn.get("silence"),
            **speed_fields(turn),
            **signal_fields(turn),
            "end_of_turn": self.endpoint_info(turn),
            "accepted": True, "decoders": turn.get("decoders", []),
            **({"speaker": turn["speaker"]} if "speaker" in turn else {}),
            "asr_speed": {"speech_ms": turn.get("speech_ms"), "input_audio_ms": input_audio_ms,
                          "processing_ms": processing_ms, "basis": "stream_packets_since_last_boundary",
                          "real_time_factor": round(processing_ms / input_audio_ms, 3)
                          if processing_ms is not None and input_audio_ms else None},
            "audio_quality": {
                "unreliable_speech_pct": turn.get("unreliable_speech_pct"),
                "basis": "clipping_or_digital_dropout_in_vad_speech",
                "recognition_accuracy_pct": None,
                **({"input_quality": {"status": "pending"}} if self.diagnostics else {}),
            },
        }

    def finish(self):
        """Finish audio immediately, then let submitted metadata updates drain."""
        if self.route_monitor:
            self.route_monitor.close()
        with self.condition:
            self.finishing = True
            self.playback_reference = None
            if not self.senior_pending:
                self.closed = True
            self.condition.notify_all()

    def close(self):
        if self.route_monitor:
            self.route_monitor.close()
        with self.condition:
            self.closed = True
            self.playback_reference = None
            jobs = [future for future, _ in self.senior_pending]
            self.senior_pending.clear()
            self.senior_inputs.clear()
            self.condition.notify_all()
        for future in jobs:
            future.cancel()


def serve_events(handler, lookup, reply):
    """Attach to an existing audio stream without taking its inference lock."""
    try:
        query = parse_qs(urlsplit(handler.path).query)
        stream_id = str(UUID(query["id"][0]))
        cursor = int(handler.headers.get("Last-Event-ID", "0"))
        if cursor < 0:
            raise ValueError
    except (ValueError, KeyError, IndexError):
        return reply(400, {"error": "Expected a stream UUID and a nonnegative event ID."})
    stream = lookup(stream_id)
    if stream is None:
        return reply(404, {"error": "Start sending audio before subscribing to events."})
    with stream.condition:
        oldest = stream.events[0][0] if stream.events else stream.next_id
        gap = cursor < oldest - 1 or cursor >= stream.next_id
        finished = stream.closed and cursor == stream.next_id - 1
    if gap:
        return reply(409, {"error": "Requested event is outside the replay buffer."})
    handler.send_response(204 if finished else 200)
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Connection", "close")
    handler.close_connection = True
    if not finished:
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("X-Accel-Buffering", "no")
    handler.end_headers()
    if finished:
        return
    handler.connection.settimeout(5)
    try:
        while True:
            with stream.condition:
                stream.condition.wait_for(lambda: stream.closed or stream.next_id > cursor + 1, timeout=15)
                batch = [event for event in stream.events if event[0] > cursor]
                closed = stream.closed
            if batch and batch[0][0] != cursor + 1:
                break
            for cursor, event, payload in batch:
                body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
                handler.wfile.write(f"id: {cursor}\nevent: {event}\ndata: {body}\n\n".encode("utf8"))
            if closed or time.monotonic() - stream.touched > 90:
                break
            if not batch:
                handler.wfile.write(b": keepalive\n\n")
            handler.wfile.flush()
    except OSError:
        pass
