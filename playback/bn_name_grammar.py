"""Use the offline grammar tool's compiled joins only as evidence, never as a replacement."""
from functools import lru_cache
from pathlib import Path

from .bn_phonetics import compiled_sounds


@lru_cache(maxsize=1)
def joins():
    path = Path(__file__).with_name("data") / "bn-name-joins.tsv"
    return {word: (left, right) for word, left, right, _ in
            (row.split("\t") for row in path.read_text(encoding="utf8").splitlines())}


def boundary(one, two):
    """Match an exact, witnessed joined form with its two parts and an intact surname."""
    a, b = sorted((one.split(), two.split()), key=len)
    return (len(a) == 2 and len(b) == 3 and a[-1] == b[-1]
            and joins().get(a[0]) == tuple(b[:2]))


def evidence(one, two, sound):
    """Classify only first-name differences. No fuzzy surname or identity lookup."""
    if one == two:
        return None
    a, b = one.split(), two.split()
    if len(a) != 2 or len(b) != 2 or a[1] != b[1]:
        return None
    first, other = a[0], b[0]
    table = joins()
    if sound(first) == sound(other):
        if first not in table and sound(first) in compiled_sounds():
            return "spelling"
        return None
    if first in table and other not in table:
        left, right = table[first]
        # Only an unchanged, concatenated suffix and a small internal spelling
        # discrepancy qualify for another listen. No different recognized names.
        if (first == left + right and len(right) >= 3 and other.endswith(right)
                and len(left) >= 3 and left[-1] in "নম"
                and other[:-len(right)].removesuffix("্") == left[:-1] + ("ন" if left[-1] == "ম" else "ম")):
            return "replay"
    return None
