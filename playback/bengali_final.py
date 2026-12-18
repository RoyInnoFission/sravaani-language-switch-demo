"""Full-precision rereading of short, completed Bengali speech turns."""
from functools import lru_cache
import logging
from math import exp, log, log10
import os
from pathlib import Path
from threading import Lock
from unicodedata import normalize

import numpy as np
from wordfreq import zipf_frequency

from playback.bengali import bengali_word, _OPENINGS
from playback import bengali_consensus
from playback.ctc_search import compact_frames, prefix_decode
from playback.live_decoder import RATE, ROOT, SraVaani

_lock = Lock()
_log = logging.getLogger(__name__)


class Context:
    """Pruned Bengali word-pair counts. Unseen pairs have no influence."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            words = data["vocab"].tobytes().decode("utf8").split("\n")
            self.vocab = {w: i for i, w in enumerate(words)}
            self.freq = data["unigrams"]
            self.total = int(data["total"])
            self.pairs = data["pairs"]
            self.counts = data["counts"]

    @lru_cache(maxsize=16384)
    def lexical(self, word):
        index = self.vocab.get(normalize("NFC", word), 0)
        count = int(self.freq[index])
        general = zipf_frequency(word, "bn") if bengali_word(word) else 0.
        corpus = min(6., log10(1 + count * 1e9 / self.total))
        # Let common inflections and names in either source compete.
        return index, count, (general + max(general, corpus)) / 2

    @lru_cache(maxsize=32768)
    def weight(self, previous, word):
        if not bengali_word(word):
            return 1.
        first, n, _ = self.lexical(previous)
        second, m, frequency = self.lexical(word)
        association = 0.
        if first and second:
            key = (first << 18) + second
            i = self.pairs.searchsorted(key)
            if i < len(self.pairs) and self.pairs[i] == key:
                count = int(self.counts[i])
                information = log(count * self.total / (n * m))
                association = max(0., min(5., information)) * count / (count + 4)
        return exp(-.5 - max(0., 4. - frequency) + .25 * association)


@lru_cache(maxsize=1)
def _load():
    try:
        context = Context(Path(ROOT) / "assets" / "bn-context.npz")
        model = SraVaani(Path(ROOT) / "models" / "sravaani_onnx", threads=min(4, os.cpu_count() or 1))
        allowed = np.unique(np.concatenate(list(model.allowed.values())))
        return model, allowed, context
    except Exception:
        _log.exception("Bengali precision model unavailable, keeping streaming decoder")
        return None


def prepare():
    # Concurrent microphone sessions share one encoder, including cold start.
    with _lock:
        return _load()


def eligible(rows):
    if any(r.get("context_terms") or r.get("decoder") == "ctc-ws" for r in rows):
        return False
    words = [w for row in rows for w in row["text"].split()]
    if not words:
        return False
    if all(bengali_word(w) for w in words):
        return True
    # Only revisit a disputed opening. A substantial language switch,
    # Latin text, digits and non-Bengali phrases retain the original route.
    if any(c.isdecimal() or not ("\u0900" <= c <= "\u09ff") for w in words for c in w):
        return False
    if not any("\u0980" <= c <= "\u09ff" for w in words for c in w):
        return False
    first = words[0]
    if all(bengali_word(w) for w in words[1:]):
        return (first in _OPENINGS or len(first) <= 3 or
                any("\u0980" <= c <= "\u09ff" for c in first))
    if any("\u0980" <= c <= "\u09ff" for c in first):
        return any("\u0900" <= c <= "\u097f" for c in first)
    return (len(rows) == 2 and rows[0]["end"] - rows[0]["start"] <= 1.
            and rows[1]["language"] == "bn" and all(bengali_word(w) for w in rows[1]["text"].split()))


def recognize(pcm, original):
    """Use unmasked language evidence. A script switch keeps the first pass."""
    return validate(pcm, decode(pcm), original)


def decode(pcm):
    """Compute a private candidate independently of the streaming draft."""
    resources = prepare()
    if resources is None:
        return None
    model, allowed, context = resources
    try:
        audio = np.pad(pcm, (RATE * 16 // 100, RATE * 32 // 100))
        scores = model.emissions(audio.tobytes())
        ids, weights = compact_frames(scores, allowed, model.blank, alternatives=8)
        pieces = {int(i): model.sp.id_to_piece(int(i)) for i in np.unique(ids)}
        return prefix_decode(ids, weights, width=12, render=model.sp.decode,
                             pieces=pieces, context_weight=context.weight)
    except Exception:
        _log.exception("Bengali precision pass failed, retaining first pass")
        return None


def validate(pcm, text, original):
    """Always apply the script, length and opening checks to the actual draft."""
    if not text:
        return None
    words = text.split()
    old = original.split()
    if not words or not all(bengali_word(w) for w in words):
        return None
    if len(words) < len(old) * .6 or len(words) > len(old) + max(4, len(old) // 3):
        return None
    opening = _OPENINGS.get(old[0]) if old else None
    if opening and normalize("NFC", words[0]) != normalize("NFC", opening):
        return None
    candidate = bengali_consensus.refine(pcm, text)
    if opening and normalize("NFC", candidate.split()[0]) != normalize("NFC", opening):
        return text
    return candidate
