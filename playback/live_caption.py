"""Revisable microphone captions. These never feed routing or turn acceptance."""
import logging
import os

import numpy as np

from playback.english_spellings import mixed_orthography
from playback import bengali
from playback.live_decoder import HOP, RATE, WIDTH


class LiveCaption:
    # Use the same audio clock as the routing crops, offset by one mic packet
    # to spread encoder work across requests. Never queue missed refreshes.
    PACKET = RATE * 16 // 100
    FIRST = HOP + PACKET
    CORE = 8 * HOP
    CONTEXT = WIDTH // 2

    def __init__(self, asr):
        self.asr = asr
        self.reset()

    def reset(self):
        self.start = self.left = self.last = None
        self.segment_start = 0
        self.prefix = np.empty(0, dtype=np.int64)
        self.text = ""
        self.agreed = 0
        self.deferred = False
        self.seen = 0
        self.language = None

    def snapshot(self):
        if self.text:
            return {"text": self.text, "language": self.language, "agreed_words": self.agreed}

    def missing_onset(self, samples):
        # VAD may withdraw a short onset for one packet while its context
        # grows. Never bridge an endpoint, buffer advance or a longer gap.
        if samples - self.seen <= self.PACKET:
            return self.snapshot()
        self.reset()

    def _decode(self, pcm, start):
        # Keep frame IDs, not strings, across overlapping windows. A CTC
        # token spanning the join must collapse exactly once. Retain only
        # the frames that have already heard sufficient right context.
        if self.start is None or (self.left == self.start and start < self.start
                                  and self.language == "bn" and bengali.eligible(self.text)):
            self.start = self.left = start
        end = len(pcm)
        allowed = self.asr.allowed[self.language if self.language in ("en", "hi", "bn") and
                                  os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on" else "mixed"]
        while True:
            a = max(self.start, self.left - 2 * self.CONTEXT)
            b = min(end, self.left + self.CORE + self.CONTEXT + HOP)
            if getattr(self, "trace", None):
                scores = self.trace.emissions("caption", a, b, pcm[a:b].tobytes())
            else:
                scores = self.asr.emissions(pcm[a:b].tobytes())
            ids = allowed[scores[:, allowed].argmax(axis=1)]
            centers = a + (np.arange(len(ids)) + .5) * (b - a) / max(1, len(ids))
            path = np.concatenate((self.prefix, ids[centers >= self.left]))
            right = self.left + self.CORE
            if b >= right + self.CONTEXT:
                core = ids[(centers >= self.left) & (centers < right)]
                self.prefix = np.concatenate((self.prefix, core))
                self.left = right
            if b == end:
                break
        if not len(path):
            return ""
        keep = (path != self.asr.blank) & np.r_[True, path[1:] != path[:-1]]
        text = self.asr.sp.decode(path[keep].tolist()).strip()
        if os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") != "on":
            text = mixed_orthography(text)
        if (self.language == "bn" and a == self.start and len(path) == len(ids) and bengali.eligible(text)
                and os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") != "on"):
            return bengali.rescore(self.asr, scores, text, live=True)
        return text

    def _show(self, text, *, prepared=False):
        # Only independent decodes count as agreement. Even an agreed word
        # remains editable, and the unfinished last word is always provisional.
        words = text.split()
        agreed = 0
        for old, new in zip(self.text.split(), words[:-1]):
            if old != new:
                break
            agreed += 1
        # Let one conflicting reading pass before replacing an established
        # prefix. Never splice two different hypotheses into a new sentence.
        collapse = self.text and not agreed and len(words) < len(self.text.split())
        if not prepared and not self.deferred and (agreed < self.agreed or collapse):
            self.deferred = True
            return
        self.deferred = False
        self.agreed = agreed
        self.text = text

    def update(self, pcm, regions, *, prepared, fixed, language, catching_up=False, segment_start=0):
        if not regions:
            return None
        # A language-specific mask belongs only to the open audio span.
        # Earlier spans come from the same completed reads as the final turn.
        if (segment_start != self.segment_start or
                (self.language != language and os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on")):
            self.reset()
            self.segment_start = segment_start
            self.text = fixed
        self.seen = len(pcm)
        self.language = language
        start = max(segment_start, regions[0]["start"])
        end = regions[-1]["end"]
        if prepared is not None:
            # A pause already paid for the full decoder. Preserve that
            # reading until we have enough new speech for another pass.
            if prepared and (end != self.last or prepared != self.text):
                self._show(prepared, prepared=True)
            self.last = end
        elif not regions[-1].get("tentative"):
            # Keep the first draft and every prepared pause. Under sustained
            # CPU pressure, do fewer optional redraws of the same speech.
            interval = 3 * HOP if catching_up and self.text else HOP
            due = start + self.FIRST if self.last is None else max(
                self.last, regions[-1]["start"]) + interval
            if end >= due:
                self.last = end
                try:
                    lookback = RATE // 8
                    if self.language == "bn" and bengali.eligible(self.text):
                        lookback += 4 * RATE // 5
                    tail = self._decode(pcm, max(segment_start, start - lookback))
                except Exception:
                    # An optional rendering pass must never lose a mic packet.
                    logging.getLogger(__name__).exception("Live caption refresh failed")
                else:
                    if tail:
                        self._show((fixed + " " + tail).strip())
        if fixed and self.text.startswith(fixed + " "):
            self.agreed = max(self.agreed, len(fixed.split()))
        return self.snapshot()
