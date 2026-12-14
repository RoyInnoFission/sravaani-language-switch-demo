"""Two CTC decoding paths over a shared encoder, with one decision per speech turn."""
from itertools import groupby
from math import sqrt
import os
import unicodedata

import numpy as np
from threadpoolctl import ThreadpoolController

from acoustic_classifier import decode_path
from playback.english_spellings import ENGLISH_SPELLINGS, mixed_orthography
from playback.ctc_search import compact_frames, english_word_weight, mixed_transcript
from playback.roman_bangla import roman_bangla
from playback.doctor_names import doctor_text
from playback.live_decoder import HOP, RATE, WIDTH, LiveModel, Stream

LANGUAGES = ("bn", "hi", "en")
CORE = 8 * HOP
CONTEXT = WIDTH // 2
BLOCK_SAMPLES = ((30 * RATE + HOP - 1) // HOP) * HOP


class TurnModel(LiveModel):
    def __init__(self, *, threads=None, **kwargs):
        super().__init__(streaming=True, threads=threads or min(4, os.cpu_count() or 1), **kwargs)
        self.vad_options.speech_pad_ms = 0
        english_word_weight("speech")  # Load the lexicon before the first microphone packet.
        # analyze() computes both the multilingual and script-conditioned token
        # paths from the same CTC emissions. Only the logits selection differs.
        self.asr.allowed["mixed"] = np.unique(np.concatenate(list(self.asr.allowed.values())))

    def same_pause(self, pcm, speech_end):
        # Verify a cached pause on Silero's original sample grid. Match the
        # full-buffer gain and the exact last speech boundary. If the shorter
        # context disagrees, run the full detector before making a decision.
        start = max(0, speech_end // 512 - 32) * 512
        if not start:
            return False
        regions = self.speech_regions(pcm, start=start)
        return bool(regions and start + regions[-1]["end"] == speech_end)


def word_languages(text):
    """Classify written words by script. Numbers, mixed-script words and symbols abstain."""
    separated = "".join(" " if unicodedata.category(c)[0] in ("P", "S") and c not in ("'", "’") else c
                        for c in text)
    for token in separated.split():
        if unicodedata.normalize("NFC", token) in ENGLISH_SPELLINGS:
            yield "en"
            continue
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
    # Require a lead of at least sqrt(leading words) over the runner-up.
    # Express that count margin as a share of all recognized words.
    needed = (best + second + sqrt(best)) / 2
    clear = bool(best >= 2 and best >= needed)
    language = leader if clear or incumbent not in ranked else incumbent
    return {"language": language, "leader": leader, "counts": counts, "words": total,
            "percent": {key: round(100 * value / total, 2) if total else 0 for key, value in counts.items()},
            "score_pct": round(100 * best / total, 2) if total else 0,
            "threshold_pct": round(100 * needed / total, 2) if total else None,
            "decisive": clear}


def span_decision(rows, incumbent=None):
    decision = decide(rows, incumbent)
    if not decision["decisive"] and decision["words"] > 1:
        durations = dict.fromkeys(LANGUAGES, 0.0)
        for row in rows:
            if row["text"].strip() and decision["counts"][row["language"]]:
                durations[row["language"]] += row["end"] - row["start"]
        if max(durations.values()) > 0:
            decision["acoustic_language"] = max(durations, key=durations.get)
    return decision


class TurnStream(Stream):
    def __init__(self, model):
        # Stream.extend uses the common frame cache. Initial language is inferred
        # by a neutral Viterbi prior each turn, including the first.
        super().__init__(model, model.languages[0])
        self.fixed = []
        self.route = None
        self.previous_turn_language = None
        self.turn_id = 1
        self.last_voice = None
        self.heard_speech = False
        self.block_prior = None
        self.blas = ThreadpoolController()
        self.refined = {}
        self.pause_key = None
        self.pause_rows = []
        self.pause_result = None

    def frame_ids(self, pcm, start, end, language):
        key = (start, end, language)
        if key not in self.refined:
            scores = self.model.asr.emissions(pcm[start:end].tobytes())
            paths = []
            for path in ("mixed", language):
                allowed = self.model.asr.allowed[path]
                paths.append(allowed[scores[:, allowed].argmax(axis=1)])
            self.refined[key] = (*paths, compact_frames(scores, self.model.asr.allowed["mixed"], self.model.asr.blank))
        return self.refined[key]

    def refine_span(self, pcm, start, end, language, complete):
        # Cache bounded, overlapping CTC windows while the caller speaks.
        # Context frames never contribute words twice. Collapse the joined
        # frame paths once so a piece crossing a window edge can stay one piece.
        left = start
        parts = [[], []]
        # Short spans benefit from one full-context decode, especially with
        # competing scripts in noise. Long spans have bounded tail work.
        whole = complete and end-start <= 2*CORE
        # A short completed span uses one full-context decode. Computing its
        # first subwindow during speech would discard that encoder pass.
        if not complete and end-start <= 2*CORE:
            return
        while left < end:
            settled = not whole and left + CORE + CONTEXT <= end
            if not complete and not settled:
                return
            right = left + CORE if settled else end
            a, b = max(start, left - CONTEXT), min(end, right + CONTEXT)
            paths = self.frame_ids(pcm, a, b, language)
            if whole:
                key = (a, b, language, "text")
                if key in self.refined:
                    return self.refined[key]
                edits = []
                mixed = mixed_transcript(*paths[2], self.model.asr.sp,
                                         render=lambda ids: mixed_orthography(self.model.asr.sp.decode(ids)), edits=edits)
                if edits:
                    self.refined[(a, b, language, "edits")] = edits
                conditioned = paths[1]
                if len(conditioned):
                    conditioned = conditioned[(conditioned != self.model.asr.blank) &
                                              np.r_[True, conditioned[1:] != conditioned[:-1]]]
                self.refined[key] = [mixed, self.model.asr.sp.decode(conditioned.tolist())]
                return self.refined[key]
            if complete:
                count = len(paths[0])
                if count:
                    centers = (np.arange(count) + .5) * (b-a) / count + a
                    central = (left <= centers) & (centers < right)
                    for pieces, ids in zip(parts, paths):
                        pieces.append(ids[central])
            left = right
        if complete:
            words = []
            for pieces in parts:
                ids = np.concatenate(pieces) if pieces else np.empty(0, dtype=int)
                if len(ids):
                    keep = (ids != self.model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
                    ids = ids[keep]
                words.append(self.model.asr.sp.decode(ids.tolist()))
            return words

    def candidates(self, pcm, regions, final):
        if not len(pcm) or not regions:
            return []
        self.extend(pcm, False)
        # The full-span multilingual CTC pass below hears the entire tail.
        # Only a short utterance or a new onset beyond the last centered cell
        # requires additional right-padded crops for acoustic routing.
        if final and (not self.cells or regions[-1]["start"] >= len(self.cells)*HOP):
            self.extend(pcm, True)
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
            if final and indices[-1] == len(path)-1:
                right = len(pcm)
            language = languages[state]
            stable = final or right + HOP <= covered
            available = len(pcm) if indices[-1] == len(path)-1 else right
            overlaps = [r for r in regions if r["start"] < available and r["end"] > left]
            start = max(left, overlaps[0]["start"] - RATE//8)
            end = min(available, overlaps[-1]["end"] + RATE//8)
            wording = self.refine_span(pcm, start, end, language, stable)
            if wording is None:
                mixed = self.partial_words(left, right, "mixed")
                alternate = self.partial_words(left, right, language)
            else:
                mixed, alternate = wording
            rows.append({"language": language, "start": (self.base+left)/RATE,
                         "end": (self.base+right)/RATE, "text": mixed_orthography(mixed),
                         "alternate": mixed_orthography(alternate)})
            edits = self.refined.get((start, end, language, "edits"))
            if edits:
                rows[-1]["edits"] = edits
        return rows

    def paused_candidates(self, pcm, regions):
        # Use the same real 125 ms of trailing context during preparation and
        # commitment. Recompute if VAD revises any boundary or speech resumes.
        key = tuple((r["start"], r["end"]) for r in regions)
        if key != self.pause_key:
            end = regions[-1]["end"] + RATE//8
            saved = self.cells
            complete = max(0, (end - WIDTH//2 + HOP//2)//HOP)
            self.cells = saved[:complete]
            try:
                self.pause_rows = self.candidates(pcm[:end], regions, True)
            finally:
                self.cells = saved
            self.pause_result = self.select(self.fixed + self.pause_rows)
            self.pause_key = key
        return self.pause_rows

    def select(self, rows):
        # The multilingual path supplies the independent word votes. Allow a
        # conditioned alternative only for matching word labels, preserving
        # minority-language words and the exact word count shown to the caller.
        decision = span_decision(rows, self.route)
        if decision["words"] == 1 and self.previous_turn_language:
            decision["language"] = self.previous_turn_language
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
                if result["text"] != row["text"]:
                    result.pop("edits", None)
            if result["text"].strip():
                selected.append(result)
        if selected:
            names = doctor_text(" ".join(row["text"] for row in selected))
            if names["name_corrections"]:
                # Reviewed replacements preserve word counts. Apply across span
                # boundaries so a doctor cue or surname in another span works.
                words = names["text"].split()
                offset = 0
                for row in selected:
                    count = len(row["text"].split())
                    corrected = " ".join(words[offset:offset+count])
                    if corrected != row["text"]:
                        row["raw_text"] = row["text"]
                        row["text"] = corrected
                    offset += count
                selected[0]["name_corrections"] = names["name_corrections"]
            if names["doctor_matches"]:
                selected[0]["doctor_matches"] = names["doctor_matches"]
        decision["conditioned_spans"] = sum(row["decoder"] == "language_conditioned" for row in selected)
        return selected, decision

    def advance(self, n):
        self.lead = (self.lead + self.pcm[:n].tobytes())[-3*RATE:]
        self.pcm = self.pcm[n:]
        self.base += n
        self.cells.clear()
        self.refined.clear()
        self.pause_key = None
        self.pause_rows = []
        self.pause_result = None

    def speech_regions(self, pcm):
        if not len(pcm):
            return []
        if self.last_voice is None:
            return self.model.speech_regions(pcm)
        # An internal ASR buffer rollover can land in the middle of a word.
        # Give VAD 32 of its 512-sample frames as context for the tail.
        prior = np.frombuffer(self.lead, dtype="<i2")[-32*512:]
        regions = self.model.speech_regions(np.concatenate((prior, pcm)))
        return [{"start": max(0, r["start"]-len(prior)), "end": r["end"]-len(prior)}
                for r in regions if r["end"] > len(prior)]

    def feed(self, data, final=False):
        self.pcm = np.concatenate((self.pcm, np.frombuffer(data, dtype="<i2")))
        committed, turns, partial = [], [], []
        live = None
        samples_to_endpoint = None
        with self.blas.limit(limits=1, user_api="blas"):
            while len(self.pcm) or (final and self.fixed):
                # An internal capacity flush preserves the same turn. Look for
                # internal pauses too when a backlogged packet spans two turns.
                pcm = self.pcm[:BLOCK_SAMPLES]
                if self.pause_key and (not np.any(pcm[self.pause_key[-1][1]:])
                                       or self.model.same_pause(pcm, self.pause_key[-1][1])):
                    regions = [{"start": start, "end": end} for start, end in self.pause_key]
                else:
                    regions = self.speech_regions(pcm)
                if regions:
                    self.heard_speech = True
                previous = self.last_voice
                boundary = None
                for region in regions:
                    if previous is not None and self.base + region["start"] - previous >= RATE:
                        boundary = previous + RATE
                        break
                    previous = self.base + region["end"]
                if previous is not None and self.base + len(pcm) - previous >= RATE:
                    boundary = previous + RATE
                capacity = len(pcm) == BLOCK_SAMPLES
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
                if observed and n - observed[-1]["end"] >= RATE//8:
                    current = self.paused_candidates(pcm[:n], observed)
                    selected, decision = self.pause_result
                    samples_to_endpoint = max(0, observed[-1]["end"] + RATE - n)
                else:
                    self.pause_key = None
                    current = self.candidates(pcm[:n], observed, closing or capacity)
                    selected, decision = self.select(self.fixed + current)
                    samples_to_endpoint = None
                    if previous is not None and not observed:
                        samples_to_endpoint = max(0, previous + RATE - self.base - n)
                if closing:
                    if selected:
                        transcript = " ".join(r["text"] for r in selected)
                        turns.append({**decision, "id": self.turn_id,
                                      "transcript": transcript, "roman_bangla": roman_bangla(transcript),
                                      "name_corrections": [edit for row in selected for edit in row.get("name_corrections", [])],
                                      "doctor_matches": [name for row in selected for name in row.get("doctor_matches", [])],
                                      "last_speech_s": previous/RATE if previous is not None else None,
                                      "endpoint_s": (self.base+n)/RATE,
                                      "reason": "pause" if boundary is not None else "stop"})
                        committed.extend(selected)
                        self.previous_turn_language = decision["language"]
                        self.turn_id += 1
                    self.advance(n)
                    self.fixed, self.route, self.block_prior, self.last_voice, self.lead = [], None, None, None, b""
                    partial, live = [], None
                    samples_to_endpoint = None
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
                "samples_to_endpoint": samples_to_endpoint,
                "processed": (self.base + min(len(self.pcm), len(self.cells)*HOP))/RATE}
