"""Supplementary Bengali whole-number search over multilingual CTC emissions."""
from collections import defaultdict
from functools import lru_cache
import re
import unicodedata

import numpy as np


# Parallel Indic code blocks use corresponding positions for most letters.
_GROUPS = {
    'a': 'অআাᱟꯥ', 'i': 'ইঈিীᱤꯏꯤ', 'u': 'উঊুূᱩ', 'e': 'এেᱮ',
    'o': 'ওোᱳᱚꯣ', 'O': 'ঔৌ', 'I': 'ঐৈ', 'k': 'কখᱠ', 'g': 'গঘᱜ',
    'c': 'চছᱪ', 'j': 'জঝᱡ', 't': 'তথটঠᱛᱴꯇꯊ', 'd': 'দধডঢᱫᱰ',
    'n': 'নণঞᱱ', 'p': 'পফᱯꯄ', 'b': 'বভ঵ᱵ', 'm': 'মᱢ', 'y': 'যᱭ',
    'r': 'রৰড়ঢ়ᱨ', 'l': 'লᱞꯜ', 's': 'সশষᱥꯁ', 'h': 'হᱦꯍ',
    '': 'ঁংঃ়্ᱹᱷᱸᱽ꯭▁ ੱ',
}
_MAP = {ch: sound for sound, chars in _GROUPS.items() for ch in chars}


def sounds(text):
    result = []
    for ch in unicodedata.normalize("NFC", text):
        if ch == "ॿ":
            ch = "ব"
        elif 0x900 <= ord(ch) < 0xd80 and ch not in _MAP:
            ch = chr(0x980 + ord(ch) % 128)
        if ch not in _MAP:
            return None
        result.append(_MAP[ch])
    return "".join(result)


def variants(word):
    yield word
    for suffix, replacements in {
        "ত্রিশ": ("তিশ", "তিরিশ", "তিরস", "ত্রস"),
        "ষট্টি": ("সোটি", "সৌটি", "সটী"),
        "ান্ন": ("ান্নো", "ান্নু"),
        "নব্বই": ("নব্বৈ", "নব্বয়"),
        "াল্লিশ": ("ালিস",),
    }.items():
        if word.endswith(suffix):
            for replacement in replacements:
                yield word[:-len(suffix)] + replacement


@lru_cache(32768)
def collapse(s):
    return re.sub(r"(.)\1+", r"\1", s)


class BengaliPaths:
    def __init__(self, sp, profile):
        self.blank = sp.get_piece_size()
        self.sp = sp
        self.size = len(profile["words"])
        self.pieces = [sounds(sp.id_to_piece(i)) for i in range(self.blank)]
        self.labels = defaultdict(set)
        self.prefix = {""}
        for n, word in enumerate(profile["words"]):
            for form in (word, *profile["aliases"].get(str(n), ())):
                for name in variants(form):
                    path = collapse(sounds(name))
                    self.labels[path].add(n)
                    self.prefix.update(path[:i] for i in range(1, len(path) + 1))

    def rank(self, scores):
        # Max-product CTC alignment. Keep the preceding token for repeat handling.
        paths = {("", self.blank): 0.}
        for frame in scores:
            # Prune by acoustic score before expanding valid number prefixes.
            top = np.argpartition(frame, -32)[-32:]
            tokens = [(i, float(frame[i])) for i in top if i != self.blank and self.pieces[i] is not None]
            nxt = {}
            for (prefix, last), score in paths.items():
                k = (prefix, self.blank)
                nxt[k] = max(nxt.get(k, -np.inf), score + float(frame[self.blank]))
                for token, cost in tokens:
                    new = prefix if last == token else collapse(prefix + self.pieces[token])
                    if new not in self.prefix:
                        continue
                    k = (new, token)
                    nxt[k] = max(nxt.get(k, -np.inf), score + cost)
            paths = dict(sorted(nxt.items(), key=lambda item: -item[1])[:48])
        values = np.full(self.size, -np.inf)
        for (path, _), score in paths.items():
            # A small length bonus counters preference for short suffixes.
            for n in self.labels.get(path, ()):
                values[n] = max(values[n], score + 0.45 * len(path))
        second, first = values.argsort()[-2:]
        if not np.isfinite(values[first]):
            return None, -np.inf, 0
        # Measure the cost relative to the unrestricted best alignment.
        return int(first), float(values[first] - scores.max(1).sum()), float(values[first] - values[second])

    def evidence(self, scores):
        value, strength, gap = self.rank(scores)
        above_blank = strength + float(scores.max(1).sum() - scores[:, self.blank].sum())
        if value is None or gap < 0.35 or strength < -8 or above_blank < 6:
            return None
        return value, strength, gap

    def verify(self, first, second, padded, reading, agreed=None):
        """Require two supported alignments and veto explicit conflicting readings."""
        a = self.evidence(first)
        # Keep an agreed CTC result unless a strong, distinct whole-word
        # alignment suggests the native search latched onto a shorter suffix.
        if agreed is not None and (a is None or a[0] == agreed or a[1] < 0 or a[2] < 3):
            return agreed
        if a is None:
            return None
        n, strength, _ = a

        def conflicts(scores):
            ids = scores.argmax(axis=1)
            ids = ids[(ids != self.blank) & np.r_[True, ids[1:] != ids[:-1]]]
            text = self.sp.decode(ids.tolist())
            known = reading(text)
            if known is not None:
                return known != n
            if any(c.isdecimal() for c in text):
                return True
            return len(text.split()) > 1 and any(reading(word) is not None for word in text.split())

        if conflicts(first) or conflicts(second):
            return None
        b = self.evidence(second)
        if b is None or (b[0] != n and b[2] < 1):
            # A third boundary is useful only with strong initial evidence.
            if strength < -1 or padded is None:
                return None
            extra = padded()
            if conflicts(extra):
                return None
            b = self.evidence(extra)
        if b is not None and b[0] == n and strength + b[1] >= -14:
            return n
        return None
