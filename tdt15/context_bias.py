"""Contextual TDT scoring. A phrase has to start acoustically before it can earn a bonus."""

from functools import lru_cache
from collections import defaultdict
import re
from .number_search import pieces, normalize
from .number_engine import ROOT


class Context:
    def __init__(self):
        paths = defaultdict(dict)
        self.coverage = {}
        self.limit = 0
        numbers = set((ROOT / "numbers-0-100.txt").read_text("utf8").splitlines())
        lines = (ROOT / "names-and-numbers.txt").read_text("utf-8-sig").splitlines()
        lines.extend(
            (ROOT / "additional-terms.txt").read_text("utf-8-sig").splitlines()
        )
        for line in dict.fromkeys(lines):
            numeric = line in numbers
            term = " ".join(re.sub(r"[.,()/-]+", " ", normalize(line)).split())
            if not term or term.isdecimal():
                continue
            try:
                ids = pieces(term)
            except ValueError:
                continue
            self.coverage[line] = ids
            # Names need a longer match than a short number. Never boost the first piece.
            for n in range(1 if numeric else 2, len(ids)):
                key = ids[:n]
                score = (1.25 if numeric else 1.1) if n + 1 == len(ids) else 0.8
                paths[key][ids[n]] = max(paths[key].get(ids[n], 0), score)
                self.limit = max(self.limit, n)
        self.paths = {
            key: tuple(row.items()) for key, row in paths.items() if len(row) <= 12
        }

    def apply(self, logits, history):
        for n in range(min(self.limit, len(history)), 0, -1):
            row = self.paths.get(tuple(history[-n:]))
            if row:
                for index, weight in row:
                    logits[index] += weight
                return


@lru_cache(1)
def context():
    return Context()


@lru_cache(1)
def _roster():
    import csv

    forms = defaultdict(set)
    with (ROOT / "roster.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            for field in ("name", "bengali", "hindi"):
                value = row[field].strip()
                if len(value.split()) >= 2:
                    forms[normalize(value).replace(" ", "")].add(value)
    return {k: next(iter(v)) for k, v in forms.items() if len(v) == 1}


def roster_spacing(text):
    words = text.split()
    result = []
    i = 0
    while i < len(words):
        for end in range(min(len(words), i + 6), i, -1):
            value = _roster().get(normalize("".join(words[i:end])))
            if value:
                result.append(value)
                i = end
                break
        else:
            result.append(words[i])
            i += 1
    return " ".join(result)
