"""Bengali rescoring of actual acoustic alternatives, with mixed-script safeguards."""
from functools import lru_cache
from math import exp
from unicodedata import normalize

import numpy as np
from wordfreq import zipf_frequency

from playback.ctc_search import compact_frames, prefix_decode
from playback.english_spellings import mixed_orthography


# Short backchannels can sound alike in Hindi and Bengali. Require both
# surrounding Bengali speech and a matching Bengali acoustic reading.
_OPENINGS = {"अच्छा": "আচ্ছা", "हाँ": "হ্যাঁ", "हां": "হ্যাঁ", "जी": "জি", "हेलो": "হেলো"}


def bengali_word(word):
    return bool(word) and all("\u0980" <= c <= "\u09ff" and not c.isdecimal() for c in word)


def eligible(text):
    words = text.split()
    if words and words[0] in _OPENINGS:
        words = words[1:]
    # Avoid forcing names, numbers and switches into a single script.
    return len(words) >= 2 and all(bengali_word(w) for w in words)


@lru_cache(maxsize=8192)
def word_weight(word):
    if not bengali_word(word):
        return 1.
    # A bounded penalty on infrequent completed words. No dictionary
    # substitution or hard vocabulary cutoff for inflections and names.
    return exp(-.4 - min(4., max(0., 4. - zipf_frequency(word, "bn"))))


def rescore(asr, scores, original, *, live=False):
    if not eligible(original) or not len(scores):
        return original
    opening = _OPENINGS.get(original.split()[0])
    allowed = asr.allowed["bn" if opening else "mixed"]
    ids, weights = compact_frames(scores, allowed, asr.blank, alternatives=4 if live else 6)
    pieces = {int(i): asr.sp.id_to_piece(int(i)) for i in np.unique(ids)}
    candidate = prefix_decode(ids, weights, width=5 if live else 10, pieces=pieces,
                              word_weight=word_weight, score_last=not live,
                              render=lambda path: mixed_orthography(asr.sp.decode(path)))
    words = candidate.split()
    count = len(original.split())
    if len(words) < max(2, count - max(1, count // 4)) or len(words) > count + max(4, count // 3):
        return original
    if not all(bengali_word(w) for w in words):
        return original
    if opening and (normalize("NFC", words[0]) != normalize("NFC", opening)
                    or words[1:] != original.split()[1:]):
        return original
    return candidate
