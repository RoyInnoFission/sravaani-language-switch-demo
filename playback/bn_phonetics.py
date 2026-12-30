"""Indian Bengali name comparison. Never output a comparison key as a name."""
import re
import unicodedata
from functools import lru_cache

# Only lexical constants are cached. Never retain caller names between sessions.
_FOLD = str.maketrans("ীূঈঊশষণৰ", "িুইউসসনর")
_NASAL = re.compile(r"ঙ্(?=[কখগঘ])|ঞ্(?=[চছজঝ])|ণ্(?=[টঠডঢ])|ন্(?=[তথদধ])|ম্(?=[পফবভ])")
# A free য may sound like জ. Keep য-ফলা and nukta (য়) distinct.
_FREE_YA = re.compile(r"(?<!্)য(?!়)")
_JOINER = re.compile("(?<=্)[\u200c\u200d](?=[ক-হ])")
# Contextual pronunciation candidates, NOT universal substitutions. Applied at
# exactly one site and only to compare an extractor spelling to literal speech.
_VARIANTS = (
    (r"^ক্ষ", "খ"), (r"(?<=.)ক্ষ", "ক্খ"),
    (r"^জ্ঞ", "গ্য"), (r"(?<=.)জ্ঞ", "গ্গ্য"),
    (r"ত্ম", "ত্ত"), (r"পদ্ম", "পদ্দ"), (r"হ্ম", "ম্হ"),
    (r"^ঋ", "রি"), (r"ৃ", "্রি"), (r"ৎ$", "ত্"),
)
_RULES = tuple((re.compile(p), r) for p, r in _VARIANTS)


def normalize(text):
    return _JOINER.sub("", unicodedata.normalize("NFC", text))


def sound(text):
    """A stability key. Keep spaces, diphthongs, aspiration and letter clusters."""
    text = normalize(text).casefold()
    # Only treat a doubled consonant after reph as an orthographic
    # variation. Keep geminates elsewhere and preserve the original spelling.
    text = re.sub(r"র্([কগচজটডতদনপবমলয])্\1", r"র্\1", text)
    return _NASAL.sub("ং", text).translate(_FOLD)


def _variations(word):
    for pattern, replacement in _RULES:
        for match in pattern.finditer(word):
            yield word[:match.start()] + replacement + word[match.end():]


def near_word(a, b):
    """One pronunciation variation. Never accept arbitrary edit distance."""
    if not (2 <= len(a) <= 60 and 2 <= len(b) <= 60):
        return False
    if not all(re.fullmatch(r"[অ-হ][ঀ-ৣ]+", w) for w in (a, b)):
        return False
    if sound(a) == sound(b):
        return True
    for x, y in ((a, b), (b, a)):
        if any(word == y for word in _variations(x)):
            return True
        for m in _FREE_YA.finditer(x):
            if x[:m.start()] + "জ" + x[m.end():] == y:
                return True
    return False


def near_given(a, b):
    """Require an identical surname and one differing given-name component."""
    left, right = a.split(), b.split()
    if not (2 <= len(left) == len(right) <= 4 and left[-1] == right[-1]):
        return False
    changed = [(x,y) for x,y in zip(left[:-1], right[:-1]) if x != y]
    return len(changed) == 1 and near_word(*changed[0])


@lru_cache(maxsize=1)
def compiled_sounds():
    from .bn_name_grammar import joins
    return frozenset(sound(word) for word in joins())


def ambiguous_short_vowel(a, b):
    """A single syllable with two plausible vowel spellings lacks a second cue."""
    left, right = a.split(), b.split()
    if len(left) != len(right) or len(left) < 2 or left[1:] != right[1:]:
        return False
    x, y = left[0], right[0]
    return bool(x != y and len(x) <= 3 and len(y) <= 3
                and x.translate(_VOWEL_FOLD) == y.translate(_VOWEL_FOLD))


_VOWEL_FOLD = str.maketrans("ীূঈঊ", "িুইউ")
