"""Two CTC decoding paths over a shared encoder, with one decision per speech turn."""
from functools import partial
from itertools import groupby
import os
from time import perf_counter

import numpy as np
from threadpoolctl import ThreadpoolController

from acoustic_classifier import decode_path
from playback.english_spellings import mixed_orthography
from playback.switch_evidence import LANGUAGES, decide, word_languages, phonetic_match, confirmed_reading
from playback.final_reading import (english_verifier_available, polarity, prepare_reading,
                                    rescore, submit_early, verify_english)
from playback.ctc_search import compact_frames, english_word_weight, mixed_transcript
from playback.roman_bangla import join_roman_bangla, roman_bangla
from playback.raw_ctc import combine_raw_ctc, decode_raw_ctc
from playback.silence import SilenceTracker
from playback.live_decoder import HOP, RATE, WIDTH, LiveModel, Stream
from playback.live_caption import LiveCaption
from playback import bengali, bengali_final
from playback.turn_endpoint import CONTEXT_MS, contextual_policy, endpoint_pause_ms, shared_pause_ms
from playback.speaking_pace import BN_QUICK_MS, QUICK_END_MS, SpeakingPace, held_sound, pace_wpm
from playback import smart_turn
from playback.interruption import caller_speech
from tdt15.pace import active_samples
from playback.caller_isolation import CallerIsolation

CORE = 8 * HOP
CONTEXT = WIDTH // 2
BLOCK_SAMPLES = ((30 * RATE + HOP - 1) // HOP) * HOP
VAD_FRAME = 512


def rising_at_cutoff(pcm, end):
    """Give a possible new syllable time to meet the VAD's minimum duration."""
    if end < 8 * VAD_FRAME or end > len(pcm):
        return False
    window = pcm[end-8*VAD_FRAME:end].astype(np.float32).reshape(8, VAD_FRAME)
    power = np.mean(window * window, axis=1)
    # Require a 9 dB rise over the local floor and at least about -45 dBFS.
    # The test only delays a decision. It cannot establish speech by itself.
    return bool(power[-1] > max(185**2, 8 * np.median(power[:6])))


def turn_speech_regions(probabilities, audio_samples, *, onset_threshold=.38,
                        offset_threshold=.16, hangover=5, minimum=2):
    """Find firm or corroboratable quiet speech in the same Silero output."""
    starts = np.flatnonzero(probabilities >= onset_threshold)
    low = probabilities < offset_threshold
    edges = np.flatnonzero(np.diff(np.r_[False, low, False]))
    stops = np.array([left for left, right in zip(edges[::2], edges[1::2], strict=True)
                      if right - left >= hangover], dtype=int)
    regions = []
    cursor = stop_index = 0
    for onset in starts:
        if onset < cursor:
            continue
        while stop_index < len(stops) and stops[stop_index] <= onset:
            stop_index += 1
        stop = stops[stop_index] if stop_index < len(stops) else len(probabilities)
        start, end = int(onset) * VAD_FRAME, min(audio_samples, int(stop) * VAD_FRAME)
        if end - start > minimum * VAD_FRAME:
            regions.append({"start": start, "end": end})
        elif regions and stop == len(probabilities) and end - start >= VAD_FRAME and probabilities[onset] >= .65:
            # Keep an already audible resumption at the right edge of the
            # packet. The next VAD pass can confirm the full minimum duration.
            regions.append({"start": start, "end": end})
        cursor = int(stop) + hangover
    if regions:
        return regions

    # Keep this lane narrow: a moderate peak and nearby supporting frames
    # must occur in a connected band of low-level speech activity.
    weak = np.flatnonzero(probabilities >= .065)
    splits = np.flatnonzero(np.diff(weak) > 4) + 1
    for group in np.split(weak, splits):
        if len(group) < 5:
            continue
        start, stop = int(group[0]), int(group[-1]) + 1
        band = probabilities[start:stop]
        if band.max() < .19 or np.count_nonzero(band >= .125) < 3:
            continue
        left, right = start * VAD_FRAME, min(audio_samples, stop * VAD_FRAME)
        if right - left >= 7 * VAD_FRAME:
            regions.append({"start": left, "end": right, "tentative": True})
    return regions


class TurnModel(LiveModel):
    bengali_precision = staticmethod(bengali_final.recognize)

    def __init__(self, *, threads=None, **kwargs):
        super().__init__(streaming=True, threads=threads or min(4, os.cpu_count() or 1), **kwargs)
        self.vad_options.speech_pad_ms = 0
        # Retain quiet syllables and soft word endings on telephone audio.
        self.vad_options.threshold = 0.38
        self.vad_options.neg_threshold = 0.16
        from faster_whisper.vad import get_vad_model
        self.turn_vad = get_vad_model()
        self.completion_model = smart_turn.load()
        english_word_weight("speech")  # Load the lexicon before the first microphone packet.
        bengali.word_weight("কথা")

    def speech_regions(self, pcm, *, start=0, audit=None):
        audio = pcm.astype("float32") / 32768
        rms = float(np.sqrt(np.mean(audio**2)))
        audio = np.clip(audio[start:] * min(20.0, .03 / max(rms, 1e-8)), -1, 1)
        if not len(audio):
            return []
        padded = np.pad(audio, (0, VAD_FRAME - len(audio) % VAD_FRAME))
        scores = self.turn_vad(padded)
        if audit is not None:
            audit.probability = round(float(scores[(len(audio)-1)//VAD_FRAME]), 4)
        regions = turn_speech_regions(scores, len(audio))
        if getattr(type(self), "measure_activity", False):
            # Preserve the endpoint regions, including their short internal gaps.
            for r in regions:
                threshold = .065 if r.get("tentative") else .16
                first = r["start"] // VAD_FRAME
                stop = (r["end"] + VAD_FRAME - 1) // VAD_FRAME
                gaps = np.flatnonzero(scores[first:stop] < threshold)
                if gaps.size:
                    r["inactive"] = tuple(((first + int(i)) * VAD_FRAME,
                                           (first + int(i) + 1) * VAD_FRAME) for i in gaps)
        return regions

    def same_pause(self, pcm, speech_end):
        # Verify a cached pause on Silero's original sample grid. Match the
        # full-buffer gain and the exact last speech boundary. If the shorter
        # context disagrees, run the full detector before making a decision.
        start = max(0, speech_end // 512 - 32) * 512
        if not start:
            return False
        regions = self.speech_regions(pcm, start=start)
        return bool(regions and start + regions[-1]["end"] == speech_end)


def preview_supported(cells, languages, regions, start, language, *, corroborated=False):
    """Check distinct, speech-bearing crops in the open span, never packet count."""
    if language not in languages or len(languages) < 3:
        return True
    index = languages.index(language)
    margins = []
    first = (start + HOP//2)//HOP
    for i in range(len(cells)-1, first-1, -1):
        if not any(r["start"] < (i+1)*HOP and r["end"] > i*HOP for r in regions):
            continue
        scores = cells[i][1]
        margins.append(scores[index] - max(v for j, v in enumerate(scores) if j != index))
        if len(margins) == 4:
            break
    # The English probe is independent. The Hindi/Bengali pair always
    # picks a side, even on English audio, so confirm it on another crop.
    if not margins or margins[0] < 1:
        return False
    if (language == "en" or corroborated) and margins[0] >= 3:
        return True
    return ((max(margins) >= 3 and sum(m >= 2 for m in margins) >= 2)
            or sum(m >= 1 for m in margins) >= 3)


def language_anchors(cells, active, languages, scripts):
    """Keep locally supported language runs even when later speech wins the turn."""
    anchors = {}
    last = {}
    for i, (_, scores, _) in enumerate(cells):
        if not active[i]:
            last.clear()
            continue
        for lang in scripts[i]:
            if lang not in languages:
                continue
            index = languages.index(lang)
            margin = scores[index] - max(v for j, v in enumerate(scores) if j != index)
            if margin < -1:
                continue
            # A single word fragment can be a loanword or a bad recognition.
            # Require nearby independent script support and a clear acoustic
            # lead. A blank CTC window between two fragments is allowed.
            if lang in last:
                prev, prior_margin = last[lang]
                # At onset the first window includes leading silence. Once
                # established, demand a sustained lead for a new language.
                if i - prev <= 2 and margin >= 3 and (not anchors or prior_margin >= 3):
                    anchors[i] = index
            last[lang] = i, margin
    return anchors


def smooth_indic_path(path, languages, cells, active):
    """Rejoin brief, weak Hindi/Bengali islands before applying a script mask."""
    if not {"hi", "bn"}.issubset(languages) or len(languages) < 3:
        return path
    revised = list(path)
    for state, group in groupby(range(len(path)), key=path.__getitem__):
        run = list(group)
        left, right = run[0], run[-1] + 1
        if (not left or right == len(path) or len(run) > 2
                or path[left-1] != path[right] or not all(active[left-1:right+1])):
            continue
        outer = path[right]
        if {languages[state], languages[outer]} != {"hi", "bn"}:
            continue
        # Require support on both sides and keep a switch supported by
        # two consecutive strong windows, even inside a longer sentence.
        if (left < 2 or right+1 >= len(path) or path[left-2] != outer or path[right+1] != outer):
            continue
        margins = [cells[i][1][state] - cells[i][1][outer] for i in run]
        if min(margins) < 3:
            revised[left:right] = [outer] * len(run)
    return revised


def switch_cut(pcm, boundary):
    """Move a coarse routing edge into a nearby dip between syllables."""
    frame = RATE // 50
    radius = 3 * HOP // 4
    if boundary < radius or boundary + radius > len(pcm):
        return boundary
    audio = pcm[boundary-radius:boundary+radius].astype(np.float32)
    power = np.mean(audio.reshape(-1, frame)**2, axis=1)
    energy = np.convolve(power, [.25, .5, .25], mode="valid")
    offsets = (np.arange(len(energy)) + 1.5) * frame - radius
    # Prefer the nearby minimum, but keep the original split if speech
    # is continuous and there is no distinct drop in energy.
    level = 10 * np.log10(1 + energy)
    best = np.argmin(level + 2 * np.abs(offsets) / radius)
    # A loud syllable before a quiet consonant can be cut off if we move
    # backwards by nearly a whole cell. Retain at least half that cell.
    if offsets[best] < -HOP//2:
        return boundary
    return boundary + int(offsets[best]) if level[best] < np.median(level) - 7 else boundary


def span_decision(rows, incumbent=None):
    decision = decide(rows, incumbent)
    if not decision["decisive"] and decision["words"] > 1:
        durations = dict.fromkeys(LANGUAGES, 0.0)
        for row in rows:
            if row["text"].strip() and decision["counts"].get(row["language"]):
                durations[row["language"]] += row.get("end", 0) - row.get("start", 0)
        if max(durations.values()) > 0:
            decision["acoustic_language"] = max(durations, key=durations.get)
    return decision


class TurnStream(Stream):
    audit = None

    def __init__(self, model, speech_check=None, *, detect_language=True, senior_events=None,
                 field=None, expecting_short=False, speaker_guard=None, browser_preview=False,
                 endpoint_context=None, endpoint_target_ms=None):
        self.speech_check = speech_check
        self.speaker_guard = speaker_guard
        self.attribution = None
        gate = getattr(speaker_guard, "gate", None)
        if (os.getenv("SRAVAANI_ATTRIBUTED_ASR") == "on" and getattr(gate, "wideband", False) is True
                and gate.progressive):
            from playback.attributed_asr import AttributedASR
            self.attribution = gate.attribution = AttributedASR(model.asr)
        self.identity = getattr(speaker_guard, "identity", None)
        history = getattr(self.identity, "speaking_pace", None)
        self.pace = history if isinstance(history, SpeakingPace) else SpeakingPace()
        self.pause_policy = None
        self.completion_scores = {}
        self.early_reading = None
        self.early_verify = None
        self.early_bengali = None
        self.proposal_pcm = None
        caller_audio = getattr(speaker_guard, "caller_audio", None)
        self.caller_audio = caller_audio if isinstance(caller_audio, CallerIsolation) else None
        # Keep the input clock aligned with the extractor's delayed output.
        # Speaker comparisons must use the same microphone domain as enrollment.
        self.source_pcm = np.empty(0, dtype="<i2")
        self.input_samples = 0
        self.open_turn = False
        self.caption = LiveCaption(model.asr) if browser_preview else None
        if browser_preview and getattr(gate, "adaptive", False) is True and os.getenv("SRAVAANI_CLASSIC_MIC") == "on":
            gate.classic_browser = True
        self.preview_backlog = 0.
        self.field = field
        self.set_context(endpoint_context, endpoint_target_ms, expecting_short=expecting_short)
        self.senior_events = senior_events
        self.senior_probe = "insufficient_speech"
        self.senior_probe_start = None
        # Stream.extend uses the common frame cache. Initial language is inferred
        # by a neutral Viterbi prior each turn, including the first.
        super().__init__(model, model.languages[0])
        self.detect_language = detect_language
        self.crop_cache = {}
        self.silence = SilenceTracker(RATE)
        self.silence_window_start = 0
        self.fixed = []
        self.route = None
        previous = getattr(self.identity, "turn_language", None)
        self.previous_turn_language = previous if detect_language and previous in LANGUAGES else None
        self.turn_id = 1
        self.interrupted_turn = None
        self.playback_start = None
        self.last_voice = None
        self.continued_until = 0
        self.heard_speech = False
        self.block_prior = None
        self.blas = ThreadpoolController()
        self.refined = {}
        self.cell_scripts = {}
        self.pause_key = None
        self.pause_rows = []
        self.pause_result = None
        self.pause_terms_prepared = False
        self.seek_terms = True
        self.pause_samples = RATE
        self.held_pause_samples = RATE
        self.held_policy = None
        self.measured_speech = self.damaged_speech = 0
        self.roman_readings = {}

    def set_context(self, context, target_ms=None, *, expecting_short=False):
        if context is not None and context not in CONTEXT_MS:
            raise ValueError("Unknown endpoint context")
        if target_ms is not None and (not context or not 200 <= target_ms <= 1500):
            raise ValueError("Invalid endpoint target")
        self.endpoint_context = context
        self.endpoint_target_ms = target_ms
        self.expecting_short = expecting_short or context == "confirmation"
        self.minimum_pause = min(QUICK_END_MS, BN_QUICK_MS, 550 if self.expecting_short else 1000,
                                 target_ms or CONTEXT_MS.get(context, 1000))

    def pace_duration(self, regions, samples):
        return self.measured_speech * 20 + samples // 16

    def turn_speed(self, transcript, end):
        duration = self.measured_speech * 20
        return {"speech_ms": duration, "speech_wpm": pace_wpm(len(transcript.split()), duration)}

    def measure_speech(self, pcm, regions, end):
        """Count clipped or digitally dropped blocks only inside accepted VAD regions."""
        for region in regions:
            audio = pcm[region["start"]:min(end, region["end"])]
            frames = audio[:len(audio) // 320 * 320].reshape(-1, 320)
            clipped = np.count_nonzero((frames >= 32112) | (frames <= -32112), axis=1) >= 4
            dropout = np.count_nonzero(frames == 0, axis=1) >= 288
            self.measured_speech += len(frames)
            self.damaged_speech += int(np.count_nonzero(clipped | dropout))

    def frame_ids(self, pcm, start, end, language, scores=None):
        key = (start, end, language)
        if key not in self.refined:
            if scores is None:
                scores = self.frame_scores(pcm, start, end)
            allowed = self.model.asr.allowed["mixed"]
            mixed = allowed[scores[:, allowed].argmax(axis=1)]
            conditioned = mixed
            if language is not None:
                conditioned_ids = self.model.asr.allowed[language]
                conditioned = conditioned_ids[scores[:, conditioned_ids].argmax(axis=1)]
            self.refined[key] = (mixed, conditioned, compact_frames(scores, allowed, self.model.asr.blank),
                                 scores.argmax(axis=1))
        return self.refined[key]

    def traced(self, kind, start, end, fn):
        trace = getattr(self, "trace", None)
        return trace.call(kind, [(self.base+start,self.base+end)], fn) if trace else fn

    def frame_scores(self, pcm, start, end):
        key = (start, end, "emissions")
        if key not in self.refined:
            if self.audit:
                self.audit.ctc(self.base+start, self.base+end)
            cached = self.attribution.scores(self.base+start, self.base+end) if self.attribution else None
            if cached is None:
                raw = pcm[start:end].tobytes()
                cached = (self.trace.emissions("span", start, end, raw)
                          if getattr(self,"trace",None) else self.model.asr.emissions(raw))
            self.refined[key] = cached
        return self.refined[key]

    def refine_span(self, pcm, start, end, language, complete):
        # Cache bounded, overlapping CTC windows while the caller speaks.
        # Context frames never contribute words twice. Collapse the joined
        # frame paths once so a piece crossing a window edge can stay one piece.
        left = start
        parts = [[], []]
        raw_parts = []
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
                self.refined[(start, end, language, "raw_ctc")] = decode_raw_ctc(paths[3], self.model.asr)
                return self.refined[key]
            if complete:
                count = len(paths[0])
                if count:
                    centers = (np.arange(count) + .5) * (b-a) / count + a
                    central = (left <= centers) & (centers < right)
                    for pieces, ids in zip(parts, paths):
                        pieces.append(ids[central])
                    raw_parts.append(paths[3][central])
            left = right
        if complete:
            self.refined[(start, end, language, "raw_ctc")] = (
                decode_raw_ctc(np.concatenate(raw_parts), self.model.asr) if raw_parts else None)
            words = []
            for pieces in parts:
                ids = np.concatenate(pieces) if pieces else np.empty(0, dtype=int)
                if len(ids):
                    keep = (ids != self.model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
                    ids = ids[keep]
                words.append(self.model.asr.sp.decode(ids.tolist()))
            return words

    def routing_path(self, active):
        if not self.detect_language:
            return [None] * len(active), {}
        languages = self.model.languages
        anchors = {}
        if not self.field and len(languages) >= 3:
            scripts = []
            for _, _, tokens in self.cells:
                # Padded cells at a provisional pause can change when speech
                # resumes. Cache by token content, never by position alone.
                ids = tuple(int(v) for v in tokens.get("mixed", ()))
                if ids not in self.cell_scripts:
                    pieces = [token for token, _ in groupby(ids) if token != self.model.asr.blank]
                    text = self.model.asr.sp.decode(pieces) if pieces else ""
                    self.cell_scripts[ids] = set(word_languages(text))
                scripts.append(self.cell_scripts[ids])
            anchors = language_anchors(self.cells, active, languages, scripts)
        path = decode_path([cell[1] for cell in self.cells], active, self.block_prior,
                           self.model.penalty, languages, anchors=anchors)
        if not self.field:
            path = smooth_indic_path(path, languages, self.cells, active)
        return path, anchors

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
        path, anchors = self.routing_path(active)
        cuts = {}
        runs = [(state, list(group)) for state, group in groupby(range(len(path)), key=path.__getitem__)]
        for (prev, before), (state, after) in zip(runs, runs[1:]):
            if (anchors and len(before) >= 2 and len(after) >= 2 and active[before[-1]] and active[after[0]]
                    and any(anchors.get(i) == prev for i in before)
                    and any(anchors.get(i) == state for i in after)):
                cuts[after[0]] = switch_cut(pcm, after[0]*HOP)
        rows = []
        for state, indices in runs:
            if not any(active[i] for i in indices):
                continue
            left = cuts.get(indices[0], indices[0]*HOP)
            right = cuts.get(indices[-1]+1, min((indices[-1]+1)*HOP, covered))
            if final and indices[-1] == len(path)-1:
                right = len(pcm)
            language = languages[state] if state is not None else None
            stable = final or indices[-1] < len(path)-1
            available = len(pcm) if indices[-1] == len(path)-1 else right
            overlaps = [r for r in regions if r["start"] < available and r["end"] > left]
            if not overlaps:
                continue
            start = max(left, overlaps[0]["start"] - RATE//8)
            end = min(available, overlaps[-1]["end"] + RATE//8)
            # Search the completed speech span, including terms crossing the
            # smaller preview windows. Cache the outcome for repeated packets.
            match = None
            if stable and self.seek_terms and self.model.asr.word_spotter is not None:
                key = (start, end, language, "ctc-ws")
                if key not in self.refined:
                    scores = self.frame_scores(pcm, start, end)
                    terms = []
                    self.refined[key] = self.model.asr.word_spotter.decode_match(
                        scores, self.model.asr.allowed[language if language and
                            os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on" else "mixed"],
                        (lambda text: text) if os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on"
                        else mixed_orthography, matches=terms)
                    self.refined[(key, "terms")] = terms
                    if self.refined[key] is not None:
                        self.refined[(key, "raw_ctc")] = decode_raw_ctc(scores.argmax(axis=1), self.model.asr)
                    if self.refined[key] is None and end-start <= 2*CORE:
                        self.frame_ids(pcm, start, end, language, scores)
                match = self.refined[key]
            if match is not None:
                rows.append({"language": language, "start": (self.base+left)/RATE,
                             "end": (self.base+right)/RATE, "text": match,
                             "alternate": match, "decoder": "ctc-ws",
                             "raw_ctc": self.refined[(key, "raw_ctc")],
                             "context_terms": self.refined[(key, "terms")]})
                continue
            wording = self.refine_span(pcm, start, end, language, stable)
            if wording is None:
                # Provisional crop tokens use grid coordinates. The refined
                # cut applies to the full audio decode and live tail only.
                grid = (indices[0]*HOP, (indices[-1]+1)*HOP)
                mixed = self.partial_words(*grid, "mixed")
                alternate = self.partial_words(*grid, language) if language is not None else mixed
                raw_ctc = decode_raw_ctc(self.partial_frames(*grid, "raw_ctc"), self.model.asr)
            else:
                mixed, alternate = wording
                raw_ctc = self.refined.get((start, end, language, "raw_ctc"))
            rows.append({"language": language, "start": (self.base+left)/RATE,
                         "end": (self.base+right)/RATE, "text": mixed_orthography(mixed),
                         "alternate": alternate if os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on"
                         else mixed_orthography(alternate), "raw_ctc": raw_ctc})
            edits = self.refined.get((start, end, language, "edits"))
            if edits:
                rows[-1]["edits"] = edits
            if stable and self.detect_language and not self.field:
                self.check_indic_reading(rows[-1], start, end)
        return rows

    def check_indic_reading(self, row, start, end):
        """Re-read only the disputed span, using existing logits, never a new encoder call."""
        match = phonetic_match(row["text"])
        if not match:
            return
        target, _ = match
        candidate = row["alternate"]
        if row["language"] != target:
            candidate = ""
            scores = self.refined.get((start, end, "emissions"))
            if scores is not None and len(scores) and target in self.model.asr.allowed:
                allowed = self.model.asr.allowed[target]
                ids = allowed[scores[:, allowed].argmax(axis=1)]
                keep = (ids != self.model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
                candidate = self.model.asr.sp.decode(ids[keep].tolist())
        if confirmed_reading(match, row["text"], candidate):
            row.update(text=candidate, alternate=candidate, language=target, decoder="indic_verified")
            row.pop("edits", None)
        else:
            # Don't force an unrelated same-script hypothesis through select().
            row["alternate"] = row["text"]
            row["phonetic_conflict"] = True

    def paused_candidates(self, pcm, regions, *, closing=False):
        # Use the same real 125 ms of trailing context during preparation and
        # commitment. Recompute if VAD revises any boundary or speech resumes.
        key = tuple((r["start"], r["end"], r.get("tentative", False)) for r in regions)
        spotter = getattr(getattr(self.model, "asr", None), "word_spotter", None)
        prepare_terms = spotter is not None and (closing or len(pcm) - regions[-1]["end"] >= RATE * 9 // 20)
        if key != self.pause_key or (prepare_terms and not self.pause_terms_prepared):
            self.discard_early_reading()
            end = regions[-1]["end"] + RATE//8
            # Longer Bengali spans would otherwise run two full encoders in
            # sequence. The previous route is only a scheduling hint. The
            # actual draft, decision and pause must independently qualify.
            proposal_ms = self.endpoint_target_ms or CONTEXT_MS.get(self.endpoint_context, BN_QUICK_MS)
            if (not closing and proposal_ms <= 1000 and self.route == "bn" and spotter is None
                    and getattr(type(self.model), "bengali_precision", None) is bengali_final.recognize
                    and end - regions[0]["start"] >= RATE * 5 // 2):
                audio = self.bengali_snapshot(pcm, regions, proposal_ms * RATE // 1000)
                if audio is not None:
                    self.early_bengali = submit_early(self.traced("bn proposal", max(0,regions[0]["start"]-2*RATE),
                        min(len(pcm),end), bengali_final.decode), audio)
                    if self.early_bengali is not None:
                        self.proposal_pcm = audio
            saved = self.cells
            complete = max(0, (end - WIDTH//2 + HOP//2)//HOP)
            self.cells = saved[:complete]
            self.seek_terms = prepare_terms
            try:
                self.pause_rows = self.candidates(pcm[:end], regions, True)
            finally:
                # Keep centered cells whose full acoustic window was present.
                # Padded cells used by the candidate are still provisional.
                saved.extend(self.cells[len(saved):complete])
                self.cells = saved
                self.seek_terms = True
            self.pause_result = self.select(self.fixed + self.pause_rows)
            gaps = [(current["start"] - prior["end"]) * 1000 / RATE
                    for prior, current in zip(regions, regions[1:])]
            wait = endpoint_pause_ms(self.pause_result[0], field=self.field, expecting_short=self.expecting_short,
                                     internal_pauses_ms=gaps)
            evidence = self.endpoint_evidence(end, regions[-1]["end"])
            speech_samples = sum(r["end"] - r["start"] for r in regions)
            last_burst_ms = (regions[-1]["end"] - regions[-1]["start"]) // 16
            if evidence is not None and self.field is None and not self.expecting_short:
                trailing_blanks, token_margin = evidence
                word_count = sum(len(row["text"].split()) for row in self.pause_result[0])
                wait = shared_pause_ms(wait, words=word_count, speech_ms=speech_samples // 16,
                                       trailing_blanks=trailing_blanks, token_margin=token_margin,
                                       last_burst_ms=last_burst_ms if gaps else None)
            # Score once, early in the silence. Never include a later onset in
            # the audio, even when a packet already contains the next phrase.
            score = None
            model = getattr(self.model, "completion_model", None)
            # A first "uh" may last less than half a second. Score even a
            # short firm onset before there are enough words to measure pace.
            if (model is not None and not self.field and wait >= 1000
                    and speech_samples >= 5 * VAD_FRAME and self.pause_result[0]
                    and not regions[-1].get("tentative")):
                if key not in self.completion_scores and not closing:
                    value = model(pcm[max(regions[0]["start"]-RATE//8, 0, end-8*RATE):end])
                    self.completion_scores[key] = value if isinstance(value, float) else None
                score = self.completion_scores.get(key)
            sound = None
            if (not self.field and wait >= 1000 and last_burst_ms <= 1000
                    and not regions[-1].get("tentative") and (speech_samples <= RATE or gaps)):
                sound = held_sound(pcm[regions[-1]["start"]:regions[-1]["end"]])
            self.pause_policy = self.pace.policy(
                self.pause_result[0], self.pace_duration(regions, speech_samples),
                gaps, wait, score, field=self.field, last_burst_ms=last_burst_ms, sound=sound)
            self.pause_policy = contextual_policy(self.pause_policy, self.pause_result[0],
                                                  self.endpoint_context, self.endpoint_target_ms,
                                                  field=self.field, gaps=gaps)
            # A tentative separated phrase must not absorb the next clean
            # reply just because its last words sounded incomplete.
            gate = getattr(self.speaker_guard, "gate", None)
            if (getattr(gate, "adaptive", False) is True and self.pause_policy["wait_ms"] > 900
                    and any(len(e) > 6 and e[6] == "separated"
                            and right > self.base + regions[-1]["start"]
                            and left < self.base + regions[-1]["end"]
                            for left, right, e, _ in gate.matches)):
                self.pause_policy = dict(self.pause_policy, wait_ms=900, cue="separated_caption")
            self.pause_samples = self.pause_policy["wait_ms"] * RATE // 1000
            if self.proposal_pcm is not None and (
                    self.pause_policy["wait_ms"] != proposal_ms
                    or self.pause_result[1].get("language") != "bn"
                    or not bengali_final.eligible(self.pause_result[0])):
                self.discard_early_reading()
            self.pause_key = key
            self.pause_terms_prepared = prepare_terms
        self.cached_regions = [dict(r) for r in regions]
        return self.pause_rows

    def endpoint_evidence(self, end, speech_end):
        # Read the tail of the actual CTC forward pass already cached for this
        # draft. Never ask the encoder or the decoder for an additional pass.
        spans = [(key[1], key[0], value) for key, value in self.refined.items()
                 if len(key) == 3 and key[2] == "emissions" and key[0] < speech_end <= key[1] <= end
                 and len(value)]
        if not spans:
            return None
        _, _, tail = max(spans, key=lambda span: span[:2])
        tail = tail[-16:]
        blank = self.model.asr.blank
        winners = tail.argmax(axis=1)
        lexical = np.flatnonzero(winners != blank)
        if not len(lexical):
            return len(winners), 0.0
        last = int(lexical[-1])
        return len(winners) - last - 1, float(tail[last, winners[last]] - tail[last, blank])

    def pause_boundary(self, pcm, regions):
        previous = self.last_voice
        protected_tail = (self.base + self.pause_key[-1][1]
                          if self.pause_key and self.pause_samples > RATE else None)
        protected_until = protected_tail + self.pause_samples if protected_tail is not None else 0
        for index in range(len(regions) + 1):
            stop = regions[index]["start"] if index < len(regions) else len(pcm)
            stop_sample = self.base + stop
            if previous is not None and stop_sample > self.continued_until:
                gap = stop_sample - previous
                # Most gaps are ordinary word boundaries. Only decode a draft
                # inside a packet if that gap could actually close a turn.
                if index and (gap >= RATE * self.minimum_pause // 1000
                              or index == len(regions) and gap >= RATE//8):
                    route = self.route
                    self.paused_candidates(pcm[:stop], regions[:index])
                    wait = self.pause_samples
                    if (index == len(regions) and gap >= wait
                            and self.pause_policy["cue"] not in {"bn_possible_onset", "possible_onset"}
                            and (self.endpoint_context or self.pause_policy["cue"] == "bn_complete"
                                 or (2 * RATE <= wait < 4 * RATE
                                     and self.pause_result[1].get("language") == "bn"))
                            and rising_at_cutoff(pcm, previous - self.base + wait)):
                        # Only once for this pause. Subsequent packets reuse
                        # the revised policy or invalidate it on speech.
                        wait = min(4 * RATE, wait + 4 * VAD_FRAME)
                        self.pause_samples = wait
                        self.pause_policy = dict(self.pause_policy, wait_ms=wait * 1000 // RATE,
                                                 cue="possible_onset" if self.endpoint_context else "bn_possible_onset")
                    if index < len(regions) and gap < wait:
                        self.route = route  # Speech continued inside this packet.
                else:
                    wait = self.held_pause_samples if not index else RATE
                # A VAD revision can remove a short burst after the caller
                # has already resumed. Keep the continuation that arrived
                # during the open pause instead of cutting retrospectively.
                resumed = index < len(regions) and (
                    RATE <= gap < wait or (
                        protected_tail is not None and 0 < protected_tail - previous <= RATE//2
                        and protected_tail < stop_sample <= protected_until))
                gate = getattr(self.speaker_guard, "gate", None)
                if (index < len(regions) and gap >= wait and getattr(gate, "adaptive", False) is True
                        and gate.wideband and gate.guard.identity.reference is not None
                        and gate.revise_endpoint(previous, previous+wait, stop_sample) is None):
                    # Bridge only onto an independently matched caller span.
                    resumed = any(a <= stop_sample < b and not enrolling and len(e) <= 6
                                  and gate.matches_caller(e[0], e[3])
                                  for a, b, e, enrolling in gate.matches)
                if resumed:
                    self.continued_until = stop_sample + 2 * VAD_FRAME
                if gap >= wait and not resumed:
                    # If a bulk packet already contains a resumption right at
                    # the cutoff, keep the captured speech together.
                    if index == len(regions) or not index or wait <= RATE or gap - wait > RATE * 2 // 25:
                        return previous, previous + wait
            if index < len(regions):
                previous = self.base + regions[index]["end"]
        return previous, None

    def select(self, rows):
        if self.detect_language and os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") == "on":
            selected = []
            for index, row in enumerate(rows):
                language = row.get("language")
                result = {k: v for k, v in row.items() if k != "alternate"}
                candidate = row.get("alternate", row["text"])
                # An isolated syllable can sound identical in both languages.
                # Preserve the unmasked reading when both neighbours agree with it.
                if (0 < index < len(rows)-1 and not self.field and not row.get("context_terms")
                        and row["end"] - row["start"] <= 2*HOP/RATE + 1e-6):
                    outer = rows[index-1]["language"]
                    if (outer == rows[index+1]["language"] and {outer, language} == {"hi", "bn"}
                            and list(word_languages(row["text"])) == [outer]):
                        language = result["language"] = outer
                        candidate = row["text"]
                # A script-restricted decode can turn a whole phrase into
                # isolated letters. Compare only readings of the same speaker-
                # screened PCM, never use a raw microphone draft for routing.
                if (os.getenv("SRAVAANI_CLASSIC_MIC") == "on" and self.caption and not self.field
                        and not row.get("context_terms") and not row.get("decoder")
                        and len(row["text"].split()) >= 3
                        and len(candidate.split())*2 <= len(row["text"].split())
                        and len("".join(candidate.split()))*2 <= len("".join(row["text"].split()))):
                    candidate = row["text"]
                    result["decoder"] = "multilingual"
                labels = list(word_languages(candidate))
                if language in LANGUAGES and candidate.strip() and all(
                        label in (language, "unknown") for label in labels):
                    result["text"] = candidate
                    if result.get("decoder") not in ("indic_verified", "multilingual"):
                        result["decoder"] = "language_conditioned"
                    if candidate != row["text"]:
                        result.pop("edits", None)
                if result["text"].strip():
                    result["roman_bangla"] = roman_bangla(result["text"], readings=self.roman_readings)
                    selected.append(result)
            decision = span_decision(selected, self.route)
            if decision["words"] == 1 and self.previous_turn_language:
                decision["language"] = self.previous_turn_language
            decision.update(language_detection_enabled=True,
                            conditioned_spans=sum(r.get("decoder") == "language_conditioned" for r in selected))
            self.route = decision["language"]
            return selected, decision
        # The multilingual path supplies the independent word votes. Allow a
        # conditioned alternative only for matching word labels, preserving
        # minority-language words and the exact word count shown to the caller.
        decision = span_decision(rows, self.route) if self.detect_language else {"language": None}
        decision["language_detection_enabled"] = self.detect_language
        if self.detect_language and decision["words"] == 1 and self.previous_turn_language:
            decision["language"] = self.previous_turn_language
        self.route = decision["language"]
        selected = []
        for row in rows:
            result = {k: v for k, v in row.items() if k != "alternate"}
            result.setdefault("decoder", "multilingual")
            labels = list(word_languages(row["text"])) if self.detect_language else []
            if (labels and result["decoder"] == "multilingual" and decision["decisive"] and row["language"] == self.route
                    and all(lang == self.route for lang in labels)
                    and labels == list(word_languages(row["alternate"]))):
                result["text"] = row["alternate"]
                result["decoder"] = "language_conditioned"
                if result["text"] != row["text"]:
                    result.pop("edits", None)
            if result["text"].strip():
                result["roman_bangla"] = roman_bangla(result["text"], readings=self.roman_readings)
                selected.append(result)
        decision["conditioned_spans"] = sum(row["decoder"] == "language_conditioned" for row in selected)
        return selected, decision

    def english_probe(self, regions, rows, decision):
        """Return the strength of an English challenge, or None to skip verification."""
        if (not self.detect_language or self.fixed or self.field or len(rows) != 1 or
                not regions or all(r.get("tentative") for r in regions) or
                "en" not in self.model.languages or decision.get("leader") == "en"):
            return None
        row = rows[0]
        text = row["text"]
        raw = (row.get("raw_ctc") or {}).get("text", "")
        start, end = regions[0]["start"], regions[-1]["end"]
        if (row.get("context_terms") or row.get("decoder") == "ctc-ws" or
                not RATE // 2 <= end-start <= 8*RATE or
                any(c.isdecimal() for c in text + raw) or polarity(text) or polarity(raw) or
                set((text + " " + raw).split()) & {"হ্যাঁ", "না", "নয়", "নেই", "বন্ধ", "বাতিল"} or
                len(set(word_languages(text))) != 1):
            return None
        en = self.model.languages.index("en")
        # A brief strong English window can be outweighed by the Viterbi
        # transition cost. Use it only to request an independent audio check.
        speech = [scores for i, (_, scores, _) in enumerate(self.cells)
                  if i * HOP < end and (i+1) * HOP > start]

        def margin(scores, idx):
            return scores[idx] - max(v for j, v in enumerate(scores) if j != idx)

        peak = max((margin(scores, en) for scores in speech), default=0.)
        if (decision["words"] == 1 and decision.get("leader") in self.model.languages
                and row["language"] != decision["leader"] and end-start <= 2*RATE):
            return row["language"] == "en" and peak >= 3
        # Short calls can be assigned a script from a single strong window.
        # Check those too, even when the English probe missed the onset.
        if row["language"] != "en" and peak < 1.25:
            if (not speech or end-start > 2*RATE or decision["words"] < 2 or
                    decision.get("leader") not in self.model.languages):
                return None
            leader = self.model.languages.index(decision["leader"])
            if sum(margin(scores, leader) >= 2 for scores in speech) >= 2:
                return None
        return row["language"] == "en" and peak >= 3

    @staticmethod
    def verification_window(regions, rows, decision, probe):
        fragment = decision["words"] == 1 and rows[0]["language"] != decision.get("leader")
        pad = RATE//8 if fragment and not probe else RATE//2
        return max(0, regions[0]["start"]-pad), regions[-1]["end"]+pad, probe, fragment

    def prepare_pause_check(self, pcm, regions, rows, decision, remaining):
        """Use the end of an existing wait, never shorten it or guess future samples."""
        if (not rows or not self.detect_language or self.field or self.fixed
                or self.early_reading is not None or self.early_verify is not None
                or (not self.pause_terms_prepared and getattr(self.model.asr, "word_spotter", None) is not None)
                or any(r.get("phonetic_conflict") or r.get("decoder") == "indic_verified" for r in rows)):
            return
        # Leave the CPU free for a resumption during the first part of a long pause.
        if remaining > RATE // 2 and self.pause_policy["cue"] != "likely_complete":
            return
        guard = self.speaker_guard
        if guard and (not self.endpoint_context or guard.during_playback or guard.suppress_preview()
                      or not guard.evidence or not guard.corroborated(guard.evidence)):
            return
        probe = self.english_probe(regions, rows, decision)
        if probe is not None:
            window = self.verification_window(regions, rows, decision, probe)
            start, end, _, fragment = window
            if end <= len(pcm) and english_verifier_available():
                verify = partial(verify_english, strong_probe=probe, fragment=fragment)
                job = submit_early(self.traced("en early",start,end,verify), pcm[start:end].copy())
                if job is not None:
                    self.early_verify = window, job
        elif self.early_bengali is None:
            self.early_reading = prepare_reading(self, pcm, regions, rows, decision)

    def decode_command(self, pcm):
        return verify_english(pcm, strong_probe=True)

    def final_reading(self, pcm, regions, rows, decision, reason):
        """Resolve script conflicts only after accepting the speaker and endpoint."""
        if any(r.get("phonetic_conflict") or r.get("decoder") == "indic_verified" for r in rows):
            return rows, decision
        probe = self.english_probe(regions, rows, decision)
        if probe is not None:
            window = self.verification_window(regions, rows, decision, probe)
            start, end, _, fragment = window
            if (self.early_verify and self.early_verify[0] == window and end <= len(pcm)
                    and reason == "pause" and rows is self.pause_result[0] and decision is self.pause_result[1]):
                heard = self.early_verify[1].result()
            else:
                heard = self.traced("en check",start,min(len(pcm),end),verify_english)(pcm[start:end], strong_probe=probe, fragment=fragment)
            if heard and not polarity(heard):
                revised = dict(rows[0], language="en", text=heard, decoder="en_verified", roman_bangla=None)
                revised.pop("edits", None)
                updated = span_decision([revised])
                if not updated["decisive"] and self.previous_turn_language:
                    updated["language"] = self.previous_turn_language
                return [revised], dict(updated, language_detection_enabled=True, conditioned_spans=0)

        reading = self.final_bengali_reading(pcm, regions, rows, decision, use_prepared=reason == "pause")
        rows, decision = reading or self.bengali_reading(pcm, regions, rows, decision)
        if (self.early_reading is not None and rows is self.pause_result[0]
                and decision is self.pause_result[1] and reason != "speaker_change"):
            rows, decision = self.early_reading.result()
        else:
            rows, decision = rescore(self, pcm, regions, rows, decision)

        # A script mask alone cannot establish a switch when the two
        # classifiers disagree or a disputed turn cannot be verified locally.
        leader = decision.get("leader")
        if self.detect_language and len(rows) == 1 and leader:
            disagreement = (decision["counts"][leader] == decision["words"]
                            and rows[0]["language"] in LANGUAGES and rows[0]["language"] != leader)
            if disagreement or (probe is not None and not english_verifier_available()):
                decision = dict(decision, decisive=False, switch_reason="audio_conflict")
        if self.detect_language and self.previous_turn_language and not decision["decisive"]:
            decision = dict(decision, language=self.previous_turn_language)
        return rows, decision

    def confirm_language(self, rows, decision, speech_ms):
        """Apply the duration rule after final rescoring, preserving any audio veto."""
        vote = decide(rows, self.previous_turn_language, speech_ms=speech_ms)
        if any(row.get("phonetic_conflict") for row in rows):
            vote.update(decisive=False, switch_reason="phonetic_conflict", language=self.previous_turn_language)
        elif vote["decisive"] and (decision.get("switch_reason") == "audio_conflict"
                                   or not any(row["language"] == vote["language"] for row in rows)):
            vote.update(decisive=False, switch_reason="audio_conflict",
                        language=self.previous_turn_language or decision["language"])
        if not vote["decisive"] and self.previous_turn_language:
            vote["language"] = self.previous_turn_language
        return {**decision, **vote}

    def bengali_snapshot(self, pcm, regions, pause_samples):
        """Prepare privately only when the current speaker check permits a draft."""
        if (self.fixed or self.field or not self.detect_language
                or not regions
                or not getattr(type(self.model), "bengali_precision", None)
                or os.environ.get("SRAVAANI_BENGALI_PRECISION", "1") == "0"
                or any(r.get("tentative") for r in regions)):
            return None
        if self.speaker_guard:
            if not self.endpoint_context or self.speaker_guard.suppress_preview() or not self.speaker_guard.evidence:
                return None
            if self.speaker_guard.during_playback and not self.speaker_guard.verified_interruption(self.turn_id):
                return None
        start = max(0, regions[0]["start"] - 2 * RATE)
        if pause_samples > RATE:
            # Longer pauses already contain the exact 800 ms used by the final
            # pass. Never substitute padding or schedule during a thinking gap.
            end = regions[-1]["end"] + RATE * 4 // 5
            if (end > len(pcm) or regions[-1]["end"] + pause_samples - len(pcm) > RATE // 2
                    or end - start > 12 * RATE or self.pause_policy is None
                    or self.pause_policy["cue"] in {"thinking", "hesitation", "unfinished",
                                                    "word_fragment", "bn_continuation"}):
                return None
            if self.speaker_guard and (self.speaker_guard.during_playback
                                       or not self.speaker_guard.corroborated(self.speaker_guard.evidence)):
                return None
            return pcm[start:end].copy()
        end = regions[-1]["end"] + RATE // 8
        padding = min(pause_samples, RATE * 4 // 5) - RATE // 8
        if end > len(pcm) or not RATE // 3 <= end + padding - start <= 12 * RATE:
            return None
        # Match the draft's 125 ms of real right context. Supply silence for
        # the rest of the prospective wait, never samples from a later onset.
        return np.pad(pcm[start:end], (0, padding))

    def prepare_bengali(self, pcm, regions, selected, decision):
        if decision.get("language") != "bn" or not bengali_final.eligible(selected):
            return None
        audio = self.bengali_snapshot(pcm, regions, self.pause_samples)
        if audio is None:
            return None
        left = max(0,regions[0]["start"]-2*RATE)
        right = min(len(pcm), regions[-1]["end"]+(RATE*4//5 if self.pause_samples>RATE else RATE//8))
        return submit_early(self.traced("bn early",left,right,self.model.bengali_precision), audio, " ".join(r["text"] for r in selected))

    def final_bengali_reading(self, pcm, regions, selected, decision, *, use_prepared=False):
        """Only publish the precision pass after a confirmed boundary."""
        if (not regions or self.fixed or len({r["language"] for r in selected}) > 1
                or not getattr(type(self.model), "bengali_precision", None)
                or os.environ.get("SRAVAANI_BENGALI_PRECISION", "1") == "0"
                or not bengali_final.eligible(selected) or all(r.get("tentative") for r in regions)):
            return None
        start = max(0, regions[0]["start"] - 2 * RATE)
        end = min(len(pcm), regions[-1]["end"] + RATE * 4 // 5)
        if not RATE // 3 <= end - start <= 12 * RATE:
            return None
        original = " ".join(r["text"] for r in selected)
        if (use_prepared and self.early_bengali is not None and self.pause_result is not None
                and selected is self.pause_result[0] and decision is self.pause_result[1]):
            text = self.early_bengali.result()
            if self.proposal_pcm is not None:
                text = bengali_final.validate(self.proposal_pcm, text, original)
        else:
            text = self.traced("bn precision", start, end, self.model.bengali_precision)(pcm[start:end], original)
        if not text:
            return None
        if text == original:
            return selected, decision
        row = {"text": text, "start": selected[0]["start"], "end": selected[-1]["end"],
               "language": "bn" if self.detect_language else None, "decoder": "bengali_precision",
               "roman_bangla": roman_bangla(text, readings=self.roman_readings),
               "raw_ctc": combine_raw_ctc(selected)}
        if self.detect_language:
            decision = {**span_decision([row], self.route), "language_detection_enabled": True,
                        "conditioned_spans": 0}
            if decision["words"] == 1 and self.previous_turn_language:
                decision["language"] = self.previous_turn_language
        return [row], decision

    def bengali_reading(self, pcm, regions, selected, decision):
        """Rescore after endpoint evaluation, preserving independent raw CTC evidence."""
        if not regions or not selected:
            return selected, decision
        revised = []
        for row in selected:
            revised.append(row)
            if row is not selected[-1]:
                continue
            text = row["text"]
            if (row.get("context_terms") or row.get("decoder") in ("ctc-ws", "indic_verified")
                    or row.get("phonetic_conflict") or not bengali.eligible(text)):
                continue
            left = round(row["start"] * RATE) - self.base
            right = min(len(pcm), round(row["end"] * RATE) - self.base)
            if left < 0 or right <= left:
                continue
            spans = [r for r in regions if r["start"] < right and r["end"] > left]
            if not spans or all(r.get("tentative") for r in spans):
                continue
            start = max(left, spans[0]["start"] - RATE // 8)
            end = min(right, spans[-1]["end"] + RATE // 8)
            # Recover low-energy onsets only inside this span. Never look
            # back into lead audio from a prior turn or language switch.
            a = max(left, start - 4 * RATE // 5)
            if end - a > 16 * RATE:
                continue
            key = (a, start, end, text, "bengali")
            if key not in self.refined:
                scores = self.refined.get((start, end, "emissions"))
                if a < start:
                    padded = np.pad(pcm[a:end], RATE * 16 // 100)
                    scores = (self.trace.emissions("bn onset",a,end,padded.tobytes())
                              if getattr(self,"trace",None) else self.model.asr.emissions(padded.tobytes()))
                if scores is None:
                    continue
                self.refined[key] = bengali.rescore(self.model.asr, scores, text)
            reading = self.refined[key]
            if reading != text:
                revised[-1] = dict(row, text=reading, decoder="bengali_ctc",
                                   roman_bangla=roman_bangla(reading, readings=self.roman_readings))
                revised[-1].pop("edits", None)
        if all(new is old for new, old in zip(revised, selected)):
            return selected, decision
        if self.detect_language:
            decision = {**span_decision(revised, self.route), "language_detection_enabled": True,
                        "conditioned_spans": sum(r.get("decoder") == "language_conditioned" for r in revised)}
        return revised, decision

    def discard_early_reading(self):
        self.proposal_pcm = None
        if self.early_verify is not None:
            self.early_verify[1].cancel()
            self.early_verify = None
        if self.early_bengali is not None:
            self.early_bengali.cancel()
            self.early_bengali = None
        if self.early_reading is not None:
            self.early_reading.cancel()
            self.early_reading = None

    def caption_ready(self, tail, regions, start, draft):
        if not self.detect_language or os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") != "on":
            return True
        if not tail:
            return False
        language = tail["language"]
        # A pause can return multilingual text when the requested mask
        # produced no tokens. Check only the open span for a conflict.
        if set(word_languages(draft)) - {language, "unknown"}:
            return False
        if self.caption.text and self.caption.language == language and self.caption.segment_start == start:
            return True
        if self.field or (not self.cells and not self.pause_key):
            return True
        # Short answers may end before a second crop. At a pause the raw
        # unmasked reading can independently confirm a strong first crop.
        raw = (tail.get("raw_ctc") or {}).get("text", "").strip()
        confirmed = bool(draft and draft.strip() == raw and set(word_languages(raw)) == {language})
        return preview_supported(self.cells, self.model.languages, regions, start, language,
                                 corroborated=confirmed)

    def advance(self, n, disposition="no_vad"):
        if self.audit:
            self.audit.resolve(self.base+n, disposition)
        self.discard_early_reading()
        if self.caption:
            self.caption.reset()
        self.lead = (self.lead + self.pcm[:n].tobytes())[-3*RATE:]
        self.pcm = self.pcm[n:]
        if self.caller_audio:
            self.source_pcm = self.source_pcm[n:]
        if getattr(self,"trace",None):
            self.trace.fallback = ""
        self.base += n
        if self.attribution:
            self.attribution.advance(self.base)
        self.cells.clear()
        self.crop_cache.clear()
        self.cell_scripts.clear()
        self.refined.clear()
        self.roman_readings.clear()
        self.completion_scores.clear()
        self.pause_policy = None
        self.pause_key = None
        self.pause_rows = []
        self.pause_result = None
        self.pause_terms_prepared = False

    def speech_regions(self, pcm):
        if not len(pcm):
            return []
        options = {"audit": self.audit} if self.audit else {}
        if self.last_voice is None:
            return self.model.speech_regions(pcm, **options)
        # An internal ASR buffer rollover can land in the middle of a word.
        # Give VAD 32 of its 512-sample frames as context for the tail.
        prior = np.frombuffer(self.lead, dtype="<i2")[-32*512:]
        regions = self.model.speech_regions(np.concatenate((prior, pcm)), **options)
        for r in regions:
            if "inactive" in r:
                r["inactive"] = tuple((a-len(prior), b-len(prior)) for a, b in r["inactive"])
        return [{**r, "start": max(0, r["start"]-len(prior)), "end": r["end"]-len(prior)}
                for r in regions if r["end"] > len(prior)]

    def preview_language(self, partial, live, preview, observed):
        """Use the open span for the badge without voting its language onto earlier words."""
        def voiced_ms(start, end):
            return round(1000 * sum(max(0, min(end, r["end"]) - max(start, r["start"]))
                                    for r in observed) / RATE)

        if live and partial:
            live = self.confirm_language(partial, live, self.measured_speech * 20 + voiced_ms(0, len(self.pcm)))
        prior = None
        for index, row in enumerate(partial):
            duration = voiced_ms(round(row["start"] * RATE) - self.base, round(row["end"] * RATE) - self.base)
            evidence = live if live and len(partial) == 1 else decide([row], speech_ms=duration)
            row["switch_supported"] = (evidence["decisive"] and evidence["language"] == row["language"]
                                       and not row.get("phonetic_conflict"))
            if row["switch_supported"] and index < len(partial) - 1:
                prior = row["language"]
        if preview:
            # The caption's script still follows the open audio. Only the
            # badge waits for enough evidence in that particular span.
            start = self.caption.segment_start
            prefix = " ".join(r["text"] for r in partial if round(r["end"] * RATE) <= self.base + start)
            tail_text = preview["text"].removeprefix(prefix).strip()
            elapsed = voiced_ms(start, len(self.pcm))
            vote = decide([{"text": tail_text}], speech_ms=elapsed)
            supported = vote["decisive"] and vote["language"] == preview["language"]
            preview["display_language"] = preview["language"] if supported else prior or self.previous_turn_language
        return live

    def interruption_candidate(self, rows, regions, source, end):
        guard = self.speaker_guard
        if (not guard or not guard.during_playback or self.playback_start is None
                or not rows or not regions or self.interrupted_turn == self.turn_id):
            return False
        # Only count active speech acquired during this playback. A pending
        # utterance before playback started must not stop the new reply.
        first = self.playback_start - self.base
        if regions[0]["start"] < first or all(r.get("tentative") for r in regions):
            return False
        text = " ".join(row["text"] for row in rows)
        if not caller_speech(text, active_samples(regions, end)):
            return False
        if not guard.verified_interruption(self.turn_id):
            return False
        segment = source[regions[0]["start"]:min(end, regions[-1]["end"])]
        # The real interference check returns a reason string or None.
        return guard.interference(segment) is None

    def feed(self, data, final=False):
        started = perf_counter()
        packet_seconds = len(data) / (2 * RATE)
        if self.audit:
            self.audit.append(data)
            self.audit.probability = None
        if getattr(self,"trace",None):
            self.trace.fallback = ""
        if self.speaker_guard and self.speaker_guard.during_playback:
            if self.playback_start is None:
                self.playback_start = self.input_samples
        else:
            self.playback_start = None
        self.input_samples += len(data) // 2
        gate = getattr(self.speaker_guard, "gate", None)
        # Capture clock runs independently of delayed or masked decoder PCM.
        silence = self.silence.feed(np.frombuffer(data, dtype="<i2"), final)
        opening_filtered = self.attribution is not None and gate.opening_pause
        if gate is not None and getattr(type(gate), "feed", None):
            with self.blas.limit(limits=1, user_api="blas"):
                data = gate.feed(data, self.model.speech_regions, self.turn_id, final)
        if self.caller_audio:
            self.source_pcm = np.concatenate((self.source_pcm, np.frombuffer(data, dtype="<i2")))
            data = self.caller_audio.feed(data, final=final, between_turns=not self.open_turn)
        samples = np.frombuffer(data, dtype="<i2")
        self.pcm = np.concatenate((self.pcm, samples))
        committed, turns, partial, rejected = [], [], [], []
        interrupt = False
        preview = None
        live = None
        samples_to_endpoint = None
        with self.blas.limit(limits=1, user_api="blas"):
            while len(self.pcm) or (final and self.fixed):
                # An internal capacity flush preserves the same turn. Look for
                # internal pauses too when a backlogged packet spans two turns.
                pcm = self.pcm[:BLOCK_SAMPLES]
                source = self.source_pcm[:len(pcm)] if self.caller_audio else pcm
                if self.pause_key and (not np.any(source[self.pause_key[-1][1]:]) or (
                        not self.pause_key[-1][2] and self.model.same_pause(source, self.pause_key[-1][1]))):
                    regions = self.cached_regions
                else:
                    regions = self.speech_regions(source)
                # Submit the speaker job before preparing CTC words for a
                # possible pause. A later, backlogged turn must not enter it.
                change = None
                probe_limit = len(regions)
                if (self.speaker_guard and getattr(type(self.speaker_guard), "transition", None)
                        and self.speaker_guard.detect_changes and not self.field and not self.expecting_short):
                    change = self.speaker_guard.transition(source, regions, self.base)
                    # Do not enroll the following voice while waiting for
                    # enough audio to classify a possible floor change.
                    for i in range(1, len(regions)):
                        if (change and self.base + regions[i]["start"] > change[1]) or (
                                not final and self.speaker_guard.pending_transition(source, regions, i)):
                            probe_limit = i
                            break
                if self.speaker_guard and regions:
                    probe_regions = [regions[0]]
                    probe_gap = RATE * self.minimum_pause // 1000 if self.endpoint_context else (
                        RATE * 55 // 100 if self.expecting_short else RATE)
                    for region in regions[1:probe_limit]:
                        if region["start"] - probe_regions[-1]["end"] >= probe_gap:
                            break
                        probe_regions.append(region)
                    self.speaker_guard.observe(self.turn_id, source, probe_regions, self.base)
                previous, boundary = self.pause_boundary(pcm, regions)
                if getattr(gate, "classic_browser", False) is True:
                    next_onset = boundary is not None and any(self.base+r["start"] >= boundary for r in regions)
                    boundary = gate.candidate_boundary(previous, boundary, self.base+len(pcm),
                                                       final or len(pcm) >= BLOCK_SAMPLES or next_onset)
                elif (boundary is not None and not final and len(pcm) < BLOCK_SAMPLES
                        and getattr(gate, "adaptive", False) is True and gate.wideband
                        and not any(self.base+r["start"] >= boundary for r in regions)):
                    # An inconclusive cut is decoder inactivity, not necessarily
                    # a pause. Allow one bounded revision before finalizing.
                    boundary = gate.revise_endpoint(previous, boundary, self.base+len(pcm))
                reason = "pause" if boundary is not None else "stop"
                if change and (boundary is None or change[1] < boundary):
                    previous, boundary = change
                    reason = "speaker_change"
                capacity = len(pcm) == BLOCK_SAMPLES
                closing = boundary is not None or (final and len(pcm) == len(self.pcm))
                n = min(len(pcm), max(0, boundary-self.base)) if boundary is not None else len(pcm)
                observed = [r for r in regions if r["start"] < n]
                if self.audit:
                    self.audit.observe(self.base, n, observed)
                if observed:
                    self.open_turn = True
                if self.speaker_guard and observed and min(len(observed), probe_limit) > len(probe_regions):
                    self.speaker_guard.observe(self.turn_id, source[:n], observed[:probe_limit], self.base)
                if previous is None and not closing and not observed:
                    # Keep enough pre-roll for VAD to recover quiet onsets.
                    drop = len(pcm) - 2*HOP
                    if drop > 0:
                        self.advance(drop)
                        if capacity:
                            continue
                    elif self.caption:
                        preview = self.caption.missing_onset(len(pcm))
                    break
                if self.senior_events and observed and isinstance(self.senior_probe, str):
                    start = observed[0]["start"]
                    end = min(n, observed[-1]["end"])
                    # Capture once before a long turn's audio buffer rolls
                    # over. Inference starts after publishing the transcript.
                    if closing or capacity:
                        from playback.senior_voice import capture_estimate_clip
                        if self.senior_events.diagnostics is True:
                            self.senior_probe = capture_estimate_clip(pcm[start:end], shorter=True)
                        else:
                            self.senior_probe = capture_estimate_clip(pcm[start:end])
                        self.senior_probe_start = self.base + start
                if observed and n - observed[-1]["end"] >= RATE//8:
                    current = self.paused_candidates(pcm[:n], observed, closing=closing)
                    selected, decision = self.pause_result
                    samples_to_endpoint = max(0, observed[-1]["end"] + self.pause_samples - n)
                    if (not closing and not capacity and self.early_bengali is None
                            and decision.get("language") == "bn"):
                        self.early_bengali = self.prepare_bengali(pcm[:n], observed, selected, decision)
                    if not closing and not capacity and self.pause_policy["cue"] not in {
                            "thinking", "unfinished", "hesitation", "word_fragment", "bn_continuation"}:
                        self.prepare_pause_check(pcm[:n], observed, selected, decision, samples_to_endpoint)
                else:
                    self.discard_early_reading()
                    self.pause_key = None
                    self.pause_policy = None
                    current = self.candidates(pcm[:n], observed, closing or capacity)
                    selected, decision = self.select(self.fixed + current)
                    samples_to_endpoint = None
                    if previous is not None and not observed:
                        self.pause_policy = self.held_policy
                        samples_to_endpoint = max(0, previous + self.held_pause_samples - self.base - n)
                if closing:
                    self.open_turn = False
                    self.continued_until = 0
                    weak_only = (self.last_voice is None and observed and
                                 all(region.get("tentative") for region in observed))
                    if weak_only:
                        raw_tokens = sum(len((row.get("raw_ctc") or {}).get("token_ids", ())) for row in current)
                        evidence = self.endpoint_evidence(min(n, observed[-1]["end"] + RATE//8), observed[-1]["end"])
                        if raw_tokens < 2 and (evidence is None or evidence[1] < 1.5):
                            if self.speaker_guard:
                                self.speaker_guard.reset_turn()
                            self.advance(n, "weak_evidence")
                            self.route = self.previous_turn_language
                            partial, live, samples_to_endpoint = [], None, None
                            continue
                    if observed and getattr(gate, "adaptive", False) is True and not gate.opening:
                        # Bind final evidence to this endpoint, even when the packet
                        # also contained a later reply.
                        gate.observe(self.base, observed)
                    opening = getattr(gate, "opening", False) is True
                    if opening and observed:
                        gate.observe_opening(source[:n], observed, self.base, final=True)
                        if gate.first_job and gate.first_job[-1] > self.base + n:
                            gate.first_job = None
                    # Offline scheduling experiments opt in via a stream subclass.
                    # Use only the closing turn, never the next buffered reply.
                    if getattr(type(self), "before_verification", None) and observed and self.speaker_guard:
                        self.before_verification(source[:n], observed, final and boundary is None)
                    interference = None
                    if self.endpoint_context and self.speaker_guard and observed and not (opening and getattr(gate, "adaptive", False)):
                        interference = self.speaker_guard.interference(source[observed[0]["start"]:observed[-1]["end"]])
                    speaker = (self.speaker_guard.decision(self.turn_id, has_transcript=bool(selected) and interference is None)
                               if self.speaker_guard and (observed or self.last_voice is not None) else None)
                    if speaker and interference and (speaker["accepted"] or speaker["status"] in {
                            "reference_required", "unverified_speaker", "insufficient_voice_evidence"}):
                        speaker.update(accepted=False, status=interference)
                    if (getattr(self, "trace", None) is not None
                            and self.caller_audio and self.caller_audio.status == "active" and speaker
                            and speaker["accepted"] and speaker.get("status") == "caller_match"
                            and (speaker.get("similarity") or 0) >= .46 and speaker.get("overlap_pct") == 0
                            and not self.fixed and observed and not self.speaker_guard.during_playback):
                        activity = speaker.get("caller_activity") or {}
                        if (activity.get("caller_ms", 0) >= 600 and not activity.get("other_ms")
                                and not activity.get("overlap_ms")):
                            # Restore clean matches only. Never reintroduce a
                            # rejected, overlapping or playback turn.
                            self.cells.clear()
                            self.refined.clear()
                            if getattr(self,"trace",None):
                                self.trace.fallback = "matched_original"
                            pcm = source
                            selected, decision = self.select(self.candidates(pcm[:n], observed, True))
                            speaker["recognition_audio"] = "matched_original"
                    if speaker and not speaker["accepted"]:
                        rejected.append({"id": self.turn_id, "last_speech_s": previous/RATE if previous is not None else None,
                                         "endpoint_s": (self.base+n)/RATE, "speaker": speaker,
                                         "reason": reason})
                        selected = []
                    elif observed or self.last_voice is not None:
                        self.heard_speech = True
                        if not selected and speaker:
                            rejected.append({"id": self.turn_id, "last_speech_s": previous/RATE,
                                             "endpoint_s": (self.base+n)/RATE,
                                             "speaker": {**speaker, "accepted": False, "status": "no_transcript"},
                                             "reason": reason})
                    if selected:
                        selected, decision = self.final_reading(pcm[:n], observed, selected, decision, reason)
                        self.measure_speech(pcm, observed, n)
                        if self.detect_language:
                            decision = self.confirm_language(selected, decision, self.measured_speech * 20)
                            for row in selected:
                                evidence = decision if len(selected) == 1 else decide(
                                    [row], speech_ms=round((row["end"] - row["start"]) * 1000))
                                row["switch_supported"] = (evidence["decisive"] and evidence["language"] == row["language"]
                                                           and not row.get("phonetic_conflict"))
                        if self.speech_check:
                            start = observed[0]["start"] if observed else n
                            end = min(n, observed[-1]["end"]) if observed else n
                            self.speech_check.submit(self.turn_id, pcm[start:min(end, start + 3*RATE)].tobytes())
                        if self.senior_events:
                            self.senior_events.stage_senior(self.turn_id, self.senior_probe, self.senior_probe_start)
                        transcript = " ".join(r["text"] for r in selected)
                        if self.detect_language and not self.fixed and self.field not in ("phone", "number"):
                            from playback.language_guard import retry_command
                            recovered = retry_command(transcript, pcm[:n], self.decode_command)
                            if recovered:
                                decision = dict(decision, recovered_command=recovered)
                        speed = self.turn_speed(transcript, self.base+n)
                        rate = pace_wpm(len(transcript.split()), speed["speech_ms"])
                        if (not weak_only and (not speaker or speaker.get("voice_match"))
                                and not getattr(self.speaker_guard, "during_playback", False)):
                            self.pace.learn(rate, [(b["start"] - a["end"]) // 16
                                                  for a, b in zip(observed, observed[1:])])
                        turns.append({**decision, "id": self.turn_id,
                                      **speed,
                                      "pause_policy": self.pause_policy if reason == "pause" else None,
                                      "decoders": list(dict.fromkeys(r.get("decoder", "unknown") for r in selected)),
                                      "transcript": transcript, "roman_bangla": join_roman_bangla(selected),
                                      "raw_ctc": combine_raw_ctc(selected),
                                      "silence": self.silence.within(self.silence_window_start, self.base+n),
                                      "name_corrections": [], "doctor_matches": [],
                                      "context_terms": list(dict.fromkeys(
                                          term for row in selected for term in row.get("context_terms", []))),
                                      "unreliable_speech_pct": round(100*self.damaged_speech/self.measured_speech, 1)
                                      if self.measured_speech else None,
                                      "last_speech_s": previous/RATE if previous is not None else None,
                                      "endpoint_s": (self.base+n)/RATE,
                                      "reason": reason})
                        if speaker:
                            if (getattr(gate, "classic_browser", False) is True and previous is not None
                                    and gate.unresolved_tail(previous, self.base+n) and speaker.get("voice_match")):
                                speaker.update(voice_match=False, status="unresolved_tail")
                            if getattr(gate, "adaptive", False) is True:
                                speaker["filtered_spans"] = gate.omissions(self.base, self.base+n)
                            turns[-1]["speaker"] = speaker
                        # A playback stop can arrive before final silence. Keep
                        # the accepted turn flag even after playback has stopped.
                        verified = (speaker and speaker.get("accepted") and speaker.get("voice_match")
                                    and speaker.get("reference_ready"))
                        if (not speaker or verified) and not self.fixed and self.field in (None, "patient_name", "caller_name"):
                            from playback.bengali_patient import review
                            name = review(transcript, pcm[:n], self.model, field=self.field)
                            if name:
                                turns[-1]["bengali_name"] = name
                        if verified and self.interruption_candidate(selected, observed, source, n):
                            self.interrupted_turn = self.turn_id
                            interrupt = True
                        turns[-1]["interruption"] = int(bool(verified) and self.interrupted_turn == self.turn_id)
                        committed.extend(selected)
                        if decision.get("decisive"):
                            self.previous_turn_language = decision["language"]
                            if self.identity is not None:
                                self.identity.turn_language = decision["language"]
                    if selected or (speaker and (observed or self.last_voice is not None)):
                        self.turn_id += 1
                        self.silence_window_start = self.base+n
                    self.senior_probe = "insufficient_speech"
                    self.senior_probe_start = None
                    disposition = "no_transcript"
                    if speaker and not speaker["accepted"]:
                        disposition = speaker["status"]
                    elif selected:
                        disposition = "verified" if speaker and getattr(self.speaker_guard, 'require_match', False) else "unguarded"
                    self.advance(n, disposition)
                    if opening and not gate.opening and not opening_filtered:
                        # A packet can contain two turns. Recheck everything
                        # beyond the endpoint before deriving another caption.
                        gate.cursor = self.base
                        rest = gate.feed(self.pcm.tobytes(), self.model.speech_regions, self.turn_id, final)
                        self.pcm = np.frombuffer(rest, dtype="<i2").copy()
                    self.measured_speech = self.damaged_speech = 0
                    self.fixed, self.route, self.block_prior, self.last_voice, self.lead = [], None, None, None, b""
                    self.held_pause_samples = RATE
                    self.held_policy = None
                    partial, live = [], None
                    samples_to_endpoint = None
                    continue
                if capacity:
                    self.measure_speech(pcm, observed, n)
                    self.fixed.extend(current)
                    if current:
                        self.block_prior = current[-1]["language"]
                    self.last_voice = previous
                    self.held_policy = self.pause_policy
                    if self.held_policy is None:
                        # A capacity rollover can land on the last syllable.
                        # Keep text cues even without enough tail for an audio score.
                        wait = endpoint_pause_ms(selected, field=self.field, expecting_short=self.expecting_short)
                        self.held_policy = self.pace.policy(selected, self.pace_duration([], 0),
                                                             [], wait, None, field=self.field)
                        self.held_policy = contextual_policy(self.held_policy, selected, self.endpoint_context,
                                                             self.endpoint_target_ms, field=self.field)
                    self.held_pause_samples = self.held_policy["wait_ms"] * RATE // 1000
                    self.advance(n, "pending_turn")
                    partial, live = selected, decision
                    continue
                partial, live = selected, decision
                if self.caption:
                    if (self.speaker_guard and getattr(type(self.speaker_guard), "suppress_preview", None)
                            and self.speaker_guard.suppress_preview()):
                        self.caption.reset()
                        preview = None
                        break
                    if self.pause_key and self.early_bengali is None:
                        partial, live = self.bengali_reading(pcm[:n], observed, selected, decision)
                    prepared = " ".join(row["text"] for row in partial) if self.pause_key else None
                    # Use the open span's own start and mask, never the
                    # majority language chosen for the assistant's reply.
                    tail = current[-1] if current else None
                    origin = round(tail["start"] * RATE) if tail else self.base
                    fixed = " ".join(row["text"] for row in partial if round(row["end"] * RATE) <= origin)
                    language = tail["language"] if tail else None
                    draft = prepared[len(fixed):] if prepared else ""
                    first = getattr(gate, "opening", False) is True
                    ready = first or self.caption_ready(tail, observed, origin-self.base, draft)
                    if self.attribution and not first and not self.fixed and (not prepared or not ready):
                        preview = self.attribution.caption(self.base, self.base+n, language)
                        if preview:
                            break
                    if not ready:
                        preview = self.caption.snapshot()
                        break
                    preview = self.caption.update(pcm[:n], observed, prepared=prepared,
                                                  fixed=fixed, language=language, segment_start=origin-self.base,
                                                  catching_up=self.preview_backlog >= .32)
                break
        if (partial and not final and not turns and not rejected
                and self.interruption_candidate(partial, observed, source, n)):
            # Pulse once per turn. The final metadata retains the decision.
            self.interrupted_turn = self.turn_id
            interrupt = True
        if gate is not None and not getattr(gate, "adaptive", False) and getattr(self.speaker_guard, "enrollment_only", False) is True:
            partial, live, preview = [], None, None
        if self.detect_language and (partial or preview):
            live = self.preview_language(partial, live, preview, observed)
        if self.speaker_guard:
            # Local captions begin before the speaker decision. They stay out
            # of SSE and the accepted transcript until the turn is finalized.
            partial = []
        for drop in rejected:
            drop["interruption"] = 0
        for turn in turns + rejected:
            turn["processed_through_s"] = self.input_samples / RATE
        result = {"committed": committed, "partial": partial, "turns": turns, "live_route": live,
                "rejected_turns": rejected,
                "silence": silence, "language_detection_enabled": self.detect_language,
                "samples_to_endpoint": samples_to_endpoint,
                "processed": (self.base + min(len(self.pcm), len(self.cells)*HOP))/RATE}
        if self.attribution:
            result["attribution"] = self.attribution.summary()
        if self.caption:
            result["live_preview"] = preview
            if os.getenv("SRAVAANI_CLASSIC_MIC") == "on" and preview:
                result["preview_turn_id"] = self.turn_id
            result["live_language_pending"] = bool(self.open_turn and self.detect_language and not preview)
            # Guarded previews may show a listening indicator, never the
            # unverified transcript's timing features or completion score.
            result["waiting_for_more"] = bool(self.open_turn and samples_to_endpoint and self.pause_policy
                                              and self.pause_policy["wait_ms"] > 1000)
            work = perf_counter() - started
            self.preview_backlog = min(1.5, max(0., self.preview_backlog + work - packet_seconds))
        result["interruption"] = int(interrupt)
        if interrupt:
            result["verified_interruption"] = True
        if self.pause_policy and samples_to_endpoint and not self.speaker_guard:
            result["live_pause"] = self.pause_policy
        isolation_status = getattr(self.speaker_guard, "isolation_status", None)
        if isinstance(isolation_status, str):
            result["caller_isolation"] = isolation_status
        if gate is not None and getattr(type(gate), "log_output", None):
            if getattr(gate, "adaptive", False) is True:
                result["voice_comparison"] = gate.latest_comparison
                result["speaker_timing"] = gate.timing()
                if final and "learning" in result["speaker_timing"]:
                    result["focus_spans"] = list(gate.spans)
            if getattr(gate, "adaptive", False) is True and gate.filtered and gate.feedback:
                a, b, reason = gate.filtered[-1]
                result["last_filtered"] = dict(start_ms=a//16, end_ms=b//16, reason=reason)
            if getattr(gate, "strict", False):
                result["speaker_tracking"] = {"tracks": len(gate.tracks.others)+1, "status": gate.status}
            if (gate.wideband or gate.adaptive or getattr(gate, "strict", False)) and gate.feedback:
                result["voice_hold_reason"] = gate.feedback
                if gate.feedback_scores:
                    result["voice_hold_scores"] = gate.feedback_scores
            gate.log_output(self.turn_id, self.base, result)
        return result
