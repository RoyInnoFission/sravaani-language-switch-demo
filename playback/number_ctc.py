"""SraVaani 1.0 CTC number search. No prompt IDs or expected values as inputs."""
from functools import lru_cache
import json
from pathlib import Path
import time
import unicodedata

import numpy as np


@lru_cache(maxsize=1)
def profiles():
    return json.loads((Path(__file__).resolve().parents[1] / "tdt15/number_profiles.json").read_text("utf8"))


def key(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().strip(" .,!à¥¤?").replace("-", " ").split())


def spellings(sp, form):
    """Allow equivalent SentencePiece splits, with a bounded number of paths."""
    encoded = tuple(sp.encode(form))
    if not encoded or sp.unk_id() in encoded:
        return ()
    pieces = "".join(sp.id_to_piece(i) for i in encoded)
    paths = [[()]]
    for end in range(1, len(pieces) + 1):
        choices = []
        for start in range(end):
            token = sp.piece_to_id(pieces[start:end])
            if token != sp.unk_id():
                choices.extend(prefix + (token,) for prefix in paths[start])
        paths.append(sorted(choices, key=len)[:4])
    return set(paths[-1]) | {encoded}


def open_text(sp, blank, scores):
    ids = scores.argmax(axis=1)
    ids = ids[(ids != blank) & np.r_[True, ids[1:] != ids[:-1]]]
    return sp.decode(ids.tolist())


class NumberSearch:
    """Sum CTC paths for complete values. Never force a best-fit value on silence."""

    def __init__(self, tokenizer, language):
        self.sp = tokenizer
        self.blank = tokenizer.get_piece_size()
        self.language = language
        self.words = profiles()[language]["words"]
        self.known = {}
        labels = {}
        # Cross-script readings can corroborate the value, never change the output script.
        for lang in ("en", "bn", "hi"):
            profile = profiles()[lang]
            for n, word in enumerate(profile["words"]):
                for form in (word, *profile["aliases"].get(str(n), ())):
                    self.known[key(form)] = n
                    if lang != language and (language, lang) != ("bn", "hi"):
                        continue
                    for ids in spellings(tokenizer, form):
                        if ids in labels and labels[ids] != n:
                            raise ValueError("Conflicting number aliases")
                        labels[ids] = n
        self.values = np.array(list(labels.values()))
        width = 2 * max(map(len, labels)) + 1
        self.paths = np.full((len(labels), width), self.blank, dtype=np.int32)
        self.last = np.array([2 * len(ids) for ids in labels])
        for row, ids in enumerate(labels):
            self.paths[row, 1:self.last[row]:2] = ids
        self.skip = self.paths[:, 2:] != self.paths[:, :-2]
        self.rows = np.arange(len(labels))
        self.lengths = [len(tokenizer.encode(word)) for word in self.words]

    def reading(self, text):
        text = key(text)
        if text.isdecimal() and len(text) <= 3:
            return int(text)
        return self.known.get(text)

    def rank(self, scores):
        # Each path alternates blanks and labels. Consecutive identical tokens
        # require an intervening blank, as in the original CTC model.
        prob = np.full(self.paths.shape, -np.inf, dtype=np.float32)
        prob[:, 0] = 0
        for frame in scores:
            step = prob.copy()
            step[:, 1:] = np.logaddexp(step[:, 1:], prob[:, :-1])
            step[:, 2:] = np.logaddexp(step[:, 2:], np.where(self.skip, prob[:, :-2], -np.inf))
            prob = step + frame[self.paths]
        ends = np.logaddexp(prob[self.rows, self.last], prob[self.rows, self.last - 1])
        values = np.full(len(self.words), -np.inf)
        np.maximum.at(values, self.values, ends)
        second, winner = np.argsort(values)[-2:]
        return int(winner), float(values[winner]), float(values[winner] - values[second])

    def open_text(self, scores):
        return open_text(self.sp, self.blank, scores)

    def single(self, scores):
        if not len(scores):
            return None
        raw = self.open_text(scores)
        known = self.reading(raw)
        if known is None and (len(key(raw).split()) > 1 or any(c.isdecimal() for c in raw)):
            return None
        value, score, margin = self.rank(scores)
        if known is not None and known != value:
            return None
        if score < scores[:, self.blank].sum() + 1 or not np.isfinite(score):
            return None
        # Use a bounded per-piece cost: longer number words require more labels.
        if margin < 1 or score < -min(15, 3 * self.lengths[value] + 1):
            return None
        if known is None and (margin < 2 or score - scores[:, self.blank].sum() < 6):
            return None
        return value

    def verified(self, scores, shifted, padded=None):
        first = self.single(scores)
        if first is None and self.language != "bn":
            return None
        if not len(scores) or np.all(scores.argmax(axis=1) == self.blank):
            return None
        second = shifted()
        if not len(second):
            return None
        other = self.single(second)
        if self.language != "bn":
            return first if first == other else None
        if first is not None and other is not None and first != other:
            return None
        from .bengali_number_paths import BengaliPaths
        if not hasattr(self, "bengali"):
            self.bengali = BengaliPaths(self.sp, profiles()["bn"])
        agreed = first if first == other else None
        if agreed is not None and any(
            self.reading(self.open_text(view)) == agreed for view in (scores, second)
        ):
            return agreed
        return self.bengali.verify(scores, second, padded, self.reading, agreed)


def decode_number(model, pcm, language):
    """Decode one isolated integer using the existing 1.0 encoder and CTC head."""
    started = time.monotonic()
    result = dict(language=language, mode="number", language_mode="isolated_number",
                  text="", value=None, spans=[], audio_ms=len(pcm) / 32, interruption=0)
    samples = np.frombuffer(pcm, dtype="<i2")
    if not np.any(samples) or not model.speech_regions(samples):
        result.update(status="no_speech")
    else:
        asr = model.asr
        if not hasattr(asr, "number_readers"):
            asr.number_readers = {}
        if language not in asr.number_readers:
            asr.number_readers[language] = NumberSearch(asr.sp, language)
        reader = asr.number_readers[language]
        # Shift the second pass by 20 ms without dropping any speech.
        value = reader.verified(
            asr.emissions(pcm),
            lambda: asr.emissions(bytes(640) + pcm),
            lambda: asr.emissions(bytes(10240) + pcm + bytes(12800)),
        )
        if value is None:
            result.update(status="uncertain")
        elif value == 0:
            result.update(status="outside_range")
        else:
            result.update(status="ok", value=value, text=reader.words[value])
    result["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
    return result
