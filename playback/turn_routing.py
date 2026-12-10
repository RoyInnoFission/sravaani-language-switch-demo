"""Two CTC decoding paths over a shared encoder, with one decision per speech turn."""
from itertools import groupby
from math import sqrt
import unicodedata

import numpy as np
from threadpoolctl import threadpool_limits

from acoustic_classifier import decode_path
from playback.live_decoder import HOP, MAX_CELLS, RATE, LiveModel, Stream

LANGUAGES = ("bn", "hi", "en")


class TurnModel(LiveModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vad_options.speech_pad_ms = 0
        # analyze() computes both the multilingual and script-conditioned token
        # paths from the same CTC emissions. Only the logits selection differs.
        self.asr.allowed["mixed"] = np.unique(np.concatenate(list(self.asr.allowed.values())))


def word_languages(text):
    """Classify written words by script. Numbers, mixed-script words and symbols abstain."""
    separated = "".join(" " if unicodedata.category(c)[0] in ("P", "S") and c not in ("'", "’") else c
                        for c in text)
    for token in separated.split():
        letters = [c for c in token if c.isalpha()]
        if not letters:
            if any(c.isdecimal() for c in token):
                yield "unknown"
            continue
        scripts = set()
        for char in letters:
            name = unicodedata.name(char, "")
            scripts.add(next((lang for script, lang in (("BENGALI", "bn"), ("DEVANAGARI", "hi"), ("LATIN", "en"))
                              if script in name), "unknown"))
        yield scripts.pop() if len(scripts) == 1 else "unknown"


def decide(rows, incumbent=None):
    counts = dict.fromkeys((*LANGUAGES, "unknown"), 0)
    for row in rows:
        for language in word_languages(row["text"]):
            counts[language] += 1
    total = sum(counts.values())
    known = total - counts["unknown"]
    first_seen = list(dict.fromkeys(lang for row in rows for lang in word_languages(row["text"]) if lang in LANGUAGES))
    ranked = sorted(first_seen, key=lambda lang: (-counts[lang], lang != incumbent))
    leader = ranked[0] if ranked else None
    best = counts[leader] if leader else 0
    second = counts[ranked[1]] if len(ranked) > 1 else 0
    # One count-standard-deviation lead over the runner-up. The required
    # percentage shrinks with evidence and increases in closely contested turns.
    needed = (best + second + sqrt(best + second)) / 2
    clear = bool(known and best >= needed)
    language = leader if clear or incumbent not in ranked else incumbent
    return {"language": language, "leader": leader, "counts": counts, "words": total,
            "percent": {key: round(100 * value / total, 2) if total else 0 for key, value in counts.items()},
            "score_pct": round(100 * best / total, 2) if total else 0,
            "threshold_pct": round(100 * needed / total, 2) if total else None,
            "decisive": clear}


class TurnStream(Stream):
    def __init__(self, model):
        # Stream.extend uses the common frame cache. Initial language is inferred
        # by a neutral Viterbi prior each turn, including the first.
        super().__init__(model, model.languages[0])
        self.fixed = []
        self.route = None
        self.turn_id = 1
        self.last_voice = None
        self.block_prior = None

    def candidates(self, pcm, regions, final):
        if not len(pcm) or not regions:
            return []
        if final:
            del self.cells[(len(pcm)+HOP-1)//HOP:]
        self.extend(pcm, final)
        if not self.cells:
            return []
        covered = min(len(pcm), len(self.cells) * HOP)
        active = [any(r["start"] < min((i+1)*HOP, covered) and r["end"] > i*HOP for r in regions)
                  for i in range(len(self.cells))]
        if not any(active):
            return []
        languages = self.model.languages
        path = decode_path([cell[1] for cell in self.cells], active, self.block_prior,
                           self.model.penalty, languages)
        rows = []
        for state, group in groupby(range(len(path)), key=path.__getitem__):
            indices = list(group)
            if not any(active[i] for i in indices):
                continue
            left, right = indices[0]*HOP, min((indices[-1]+1)*HOP, covered)
            language = languages[state]
            if final:
                # Refine both paths in one utterance-level encoder pass, with
                # silence trimmed but a small amount of context on either side.
                overlaps = [r for r in regions if r["start"] < right and r["end"] > left]
                start = max(left, overlaps[0]["start"] - RATE//8)
                end = min(right, overlaps[-1]["end"] + RATE//8)
                scores = self.model.asr.emissions(pcm[start:end].tobytes())
                def decode(key):
                    allowed = self.model.asr.allowed[key]
                    ids = allowed[scores[:, allowed].argmax(axis=1)]
                    if not len(ids):
                        return ""
                    keep = (ids != self.model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
                    return self.model.asr.sp.decode(ids[keep].tolist())
            else:
                def decode(key):
                    return self.partial_words(left, right, key)
            mixed, alternate = decode("mixed"), decode(language)
            rows.append({"language": language, "start": (self.base+left)/RATE,
                         "end": (self.base+right)/RATE, "text": mixed, "alternate": alternate})
        return rows

    def select(self, rows, final=False):
        # The multilingual path supplies the independent word votes. Allow a
        # conditioned alternative only for matching word labels, preserving
        # minority-language words and the exact word count shown to the caller.
        decision = decide(rows, self.route)
        if final:
            decision["language"] = decision["leader"]
        self.route = decision["language"]
        selected = []
        for row in rows:
            result = {k: v for k, v in row.items() if k != "alternate"}
            result["decoder"] = "multilingual"
            labels = list(word_languages(row["text"]))
            if (decision["decisive"] and row["language"] == self.route and labels
                    and all(lang == self.route for lang in labels)
                    and labels == list(word_languages(row["alternate"]))):
                result["text"] = row["alternate"]
                result["decoder"] = "language_conditioned"
            if result["text"].strip():
                selected.append(result)
        decision["conditioned_spans"] = sum(row["decoder"] == "language_conditioned" for row in selected)
        return selected, decision

    def advance(self, n):
        self.lead = (self.lead + self.pcm[:n].tobytes())[-3*RATE:]
        self.pcm = self.pcm[n:]
        self.base += n
        self.cells.clear()

    def feed(self, data, final=False):
        self.pcm = np.concatenate((self.pcm, np.frombuffer(data, dtype="<i2")))
        committed, turns, partial = [], [], []
        live = None
        with threadpool_limits(limits=1, user_api="blas"):
            while len(self.pcm) or (final and self.fixed):
                # An internal capacity flush preserves the same turn. Look for
                # internal pauses too when a backlogged packet spans two turns.
                pcm = self.pcm[:MAX_CELLS*HOP]
                regions = self.model.speech_regions(pcm) if len(pcm) else []
                previous = self.last_voice
                boundary = None
                for region in regions:
                    if previous is not None and self.base + region["start"] - previous >= RATE:
                        boundary = previous + RATE
                        break
                    previous = self.base + region["end"]
                if previous is not None and self.base + len(pcm) - previous >= RATE:
                    boundary = previous + RATE
                capacity = len(pcm) == MAX_CELLS*HOP
                closing = boundary is not None or (final and len(pcm) == len(self.pcm))
                n = min(len(pcm), max(0, boundary-self.base)) if boundary is not None else len(pcm)
                observed = [r for r in regions if r["start"] < n]
                if previous is None and not closing and not observed:
                    # Keep enough pre-roll for VAD to recover quiet onsets.
                    drop = len(pcm) - 2*HOP
                    if drop > 0:
                        self.advance(drop)
                        if capacity:
                            continue
                    break
                current = self.candidates(pcm[:n], observed, closing or capacity)
                all_rows = self.fixed + current
                selected, decision = self.select(all_rows, final=closing)
                if closing:
                    if selected:
                        turns.append({**decision, "id": self.turn_id,
                                      "transcript": " ".join(r["text"] for r in selected),
                                      "last_speech_s": previous/RATE if previous is not None else None,
                                      "endpoint_s": (self.base+n)/RATE,
                                      "reason": "pause" if boundary is not None else "stop"})
                        committed.extend(selected)
                        self.turn_id += 1
                    self.advance(n)
                    self.fixed, self.route, self.block_prior, self.last_voice, self.lead = [], None, None, None, b""
                    partial, live = [], None
                    continue
                if capacity:
                    self.fixed.extend(current)
                    if current:
                        self.block_prior = current[-1]["language"]
                    self.last_voice = previous
                    self.advance(n)
                    partial, live = selected, decision
                    continue
                partial, live = selected, decision
                break
        return {"committed": committed, "partial": partial, "turns": turns, "live_route": live,
                "processed": (self.base + min(len(self.pcm), len(self.cells)*HOP))/RATE}
