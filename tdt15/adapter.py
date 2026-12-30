"""SraVaani 1.5 TDT adapter for the main branch's source-timed worker.
It deliberately does not pretend TDT emits CTC scores. Keep the original
sample ledger, pause handling, speaker checks and language voting.
"""

import time
import numpy as np
from functools import lru_cache
from collections import Counter
from playback.turn_routing import TurnModel, TurnStream, smart_turn
from playback.switch_evidence import word_languages
from .speech_router import Recognizer, PROFILES
from .pace import PaceTotals, active_samples, metrics


@lru_cache(1)
def engine():
    return Recognizer(threads=4)


class Stream15(TurnStream):
    def __init__(self, model, *args, **kwargs):
        super().__init__(model, *args, **kwargs)
        self.last_crop = None
        self.active_count = 0
        self.totals = PaceTotals()
        self.caption = None  # TDT draft handled by the dedicated preview stream

    def candidates(self, pcm, regions, final):
        if not regions or not len(pcm):
            return []
        start = max(0, regions[0]["start"] - 3840)
        end = min(len(pcm), regions[-1]["end"] + 2000)
        if end <= start:
            return []
        # Throttle interim work. Never reuse an earlier revision for a final.
        if not final and end - start < 6400:
            return []
        key = (self.base + start, self.base + end)
        if self.last_crop:
            old, rows = self.last_crop
            if not final and (
                old == key or (key[0] == old[0] and 0 <= key[1] - old[1] < 12800)
            ):
                return rows
        x = pcm[start:end].astype("float32") / 32768.0
        hyp = self.model.read(x)
        self.last_status = hyp.get("status")
        text = hyp["text"].strip()
        if not text:
            return []
        lang = self.model.selected
        if lang == "auto":
            labels = Counter(k for k in word_languages(text) if k in PROFILES)
            lang = (
                labels.most_common(1)[0][0]
                if labels
                else self.previous_turn_language or "unknown"
            )
        row = dict(
            start=(self.base + regions[0]["start"]) / 16000,
            end=(self.base + min(len(pcm), regions[-1]["end"])) / 16000,
            language=lang,
            text=text,
            decoder="tdt15_" + self.model.task,
        )
        if hyp.get("value") is not None:
            row["number"] = int(hyp["value"])
        self.last_crop = (key, [row])
        return [row]

    def prepare_pause_check(self, *args):
        pass

    def prepare_bengali(self, *args):
        return None

    def decode_command(self, pcm):
        if self.model.task == "speech":
            reader = self.model.reader
            return reader.open.decode(reader.encoder(pcm.astype("float32") / 32768), "en")

    def final_reading(self, pcm, regions, rows, decision, reason):
        return rows, decision

    def measure_speech(self, pcm, regions, end):
        super().measure_speech(pcm, regions, end)
        self.active_count += active_samples(regions, end)

    def pace_duration(self, regions, samples):
        end = regions[-1]["end"] if regions else 0
        return round((self.active_count + active_samples(regions, end)) / 16)

    def turn_speed(self, transcript, end):
        result = metrics(transcript, self.active_count, end - self.silence_window_start)
        self.totals.add(result)
        return result

    def advance(self, n, disposition="no_vad"):
        if disposition not in ("pending_turn", "no_vad"):
            self.active_count = 0
        self.last_crop = None
        super().advance(n, disposition)

    def feed(self, *args, **kwargs):
        r = super().feed(*args, **kwargs)
        r["processed"] = self.input_samples / 16000
        return r


@lru_cache(1)
def timing():
    from faster_whisper.vad import get_vad_model

    return get_vad_model(), smart_turn.load()


class Model15(TurnModel):
    model_label = "SraVaani-1.5-INT8-TDT"
    stream_class = Stream15
    measure_activity = True
    bengali_precision = None
    languages = ("bn", "hi", "en")

    def __init__(self, lang="auto", task="speech"):
        if (
            lang not in (*self.languages, "auto")
            or task not in ("speech", "number")
            or (task == "number" and lang == "auto")
        ):
            raise ValueError("Choose Bengali, Hindi or English for numbers.")
        self.selected, self.task = lang, task
        self.turn_vad, self.completion_model = timing()
        self.asr = self
        self.word_spotter = None
        self.reader = engine()

    @property
    def mask(self):
        return "trilingual" if self.selected == "auto" else self.selected

    def read(self, x):
        if self.task == "number":
            return self.reader.decode(x, self.selected, "number")
        return dict(
            text=self.reader.open.decode(self.reader.encoder(x), self.mask), status="ok"
        )

    def utterance(self, pcm, language, field):
        started = time.monotonic()
        raw = np.frombuffer(pcm, "<i2")
        x = raw.astype("float32") / 32768
        regions = self.speech_regions(raw)
        active = active_samples(regions, len(raw))
        if field == "number":
            r = self.reader.decode(x, language, "number")
            return dict(
                r,
                spans=[],
                language_mode="isolated_number",
                audio_ms=len(pcm) / 32,
                **metrics(r["text"], active, len(raw)),
            )
        text = ""
        spans = []
        if regions:
            mask = language if language != "auto" else "trilingual"
            text = self.reader.open.decode(self.reader.encoder(x), mask)
            if text and not field:
                spans = [
                    dict(
                        start=0,
                        end=len(x) / 16000,
                        language=language,
                        text=text,
                        decoder="tdt15_speech",
                    )
                ]
        return dict(
            text=text,
            **metrics(text, active, len(raw)),
            language=language,
            spans=spans,
            audio_ms=len(pcm) / 32,
            elapsed_ms=round((time.monotonic() - started) * 1000),
            language_mode="native_phone_candidate" if field else "language_conditioned",
        )
