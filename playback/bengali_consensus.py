"""Optional word substitutions for the Bengali final pass only."""
import logging
from threading import Lock
from unicodedata import normalize

from playback.bengali import bengali_word

_lock = Lock()
_experts = None


def configure(experts=None):
    """Install a local callable returning two independent readings of int16 PCM."""
    global _experts
    with _lock:
        _experts = experts


def refine(pcm, first):
    with _lock:
        if _experts is None:
            return first
        try:
            second, third = _experts(pcm)
            for reading in (first, second, third):
                words = reading.split()
                if not words or len(words) > 128 or not all(map(bengali_word, words)):
                    return first
            result = vote(first, second, third)
            return first if normalize('NFC', first) == result else result
        except Exception:
            logging.getLogger(__name__).exception("Bengali consensus unavailable")
            return first


def align_words(anchor, other):
    # An even slot holds insertions, an odd slot holds one aligned token.
    n, m = len(anchor), len(other)
    costs = [list(range(m + 1))]
    for i, word in enumerate(anchor, 1):
        row = [i]
        for j, candidate in enumerate(other, 1):
            row.append(min(costs[-1][j - 1] + (word != candidate),
                           costs[-1][j] + 1, row[-1] + 1))
        costs.append(row)
    slots = [[] for _ in range(2*n + 1)]
    i, j = n, m
    while i or j:
        if i and j and costs[i][j] == costs[i-1][j-1] + (anchor[i-1] != other[j-1]):
            slots[2*i-1].append(other[j-1])
            i -= 1
            j -= 1
        elif j and costs[i][j] == costs[i][j-1] + 1:
            slots[2*i].insert(0, other[j-1])
            j -= 1
        else:
            i -= 1
    return slots

def vote(first, second, third):
    """Require both alternatives to agree at an existing word position."""
    a, b, c = (normalize('NFC', s).split() for s in (first, second, third))
    result = []
    for i, (left, right) in enumerate(zip(align_words(a, b), align_words(a, c))):
        if i % 2 and left and left == right:
            result.extend(left)
        elif i % 2:
            result.append(a[i//2])
    return ' '.join(result)
