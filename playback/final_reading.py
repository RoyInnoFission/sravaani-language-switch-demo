"""Shared speculative worker and final rescoring for Hindi and English."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import logging
from math import exp
import os
from threading import BoundedSemaphore, Lock
from types import SimpleNamespace
import numpy as np
from wordfreq import zipf_frequency
from playback.ctc_search import compact_frames, prefix_decode
from playback.english_spellings import mixed_orthography
from playback.turn_endpoint import STRUCTURED_FIELDS

_lock = Lock()
_early = ThreadPoolExecutor(max_workers=1, thread_name_prefix="early-final")
_slot = BoundedSemaphore(1)
_POLARITY = frozenset({"हाँ", "हां", "नहीं", "नही", "ना", "मत", "जी", "कभी", "बिना",
                       "yes", "no", "not", "never", "without", "cancel", "stop"})


def polarity(text):
    words = text.casefold().replace("’", "").replace("'", "").split()
    negatives = {"not", "dont", "wont", "didnt", "isnt", "havent", "hasnt", "hadnt",
                 "doesnt", "werent", "couldnt", "wouldnt", "shouldnt", "arent", "wasnt",
                 "cant", "cannot", "mustnt"}
    return ["not" if w in negatives else w for w in words if w in _POLARITY or w in negatives]


def apply_reading(row, decision, text, decoder):
    """Recompute counts after a boundary change and preserve raw acoustic evidence."""
    if text == row["text"] or polarity(row["text"]) != polarity(text):
        return [row], decision
    from playback.turn_routing import span_decision
    revised = dict(row, text=text, decoder=decoder)
    revised.pop("edits", None)
    updated = span_decision([revised], decision["language"])
    if updated["language"] != decision["language"]:
        return [row], decision
    return [revised], dict(decision, **updated, conditioned_spans=0)


@lru_cache(maxsize=1)
def english_model():
    from acoustic_classifier import ROOT
    from faster_whisper import WhisperModel
    return WhisperModel(str(ROOT / "models" / "whisper-base"), device="cpu", compute_type="int8",
                        cpu_threads=3, local_files_only=True)


def english_verifier_available():
    from acoustic_classifier import ROOT
    return (os.getenv("SRAVAANI_VERIFY_ENGLISH", "1") != "0" and
            (ROOT / "models" / "whisper-base" / "model.bin").is_file())


def verify_english(pcm, *, strong_probe=False, fragment=False):
    """Independently check a disputed script. Forcing language=en would bias this test."""
    if not 0 < len(pcm) <= 9*16000 or not english_verifier_available():
        return None
    try:
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_compression_ratio, get_suppressed_tokens

        with _lock:
            model = english_model()
            if not model.model.is_multilingual:
                return None
            # At most eight seconds of speech and one second of context.
            # Share one ten-second encoder pass between detection and decoding.
            features = model.feature_extractor(pcm.astype(np.float32) / 32768, padding=160000)
            encoded = model.encode(pad_or_trim(features, 1000))
            language, confidence = model.model.detect_language(encoded)[0][0]
            # A strong English crop plus a failed script mask sometimes
            # yields just one stray character. Require a cleaner decode
            # below when resolving that specific conflict.
            threshold = (.45 if fragment else .65) if strong_probe else .85
            if language != "<|en|>" or confidence < threshold:
                return None
            tokenizer = Tokenizer(model.hf_tokenizer, True, task="transcribe", language="en")
            prompt = tokenizer.sot_sequence + [tokenizer.no_timestamps]
            result = model.model.generate(
                encoded, [prompt], beam_size=3, max_length=64, return_scores=True,
                return_no_speech_prob=True, suppress_blank=True,
                suppress_tokens=get_suppressed_tokens(tokenizer, [-1]))[0]
        tokens = result.sequences_ids[0]
        if not tokens or len(tokens) + len(prompt) >= 64 or result.no_speech_prob >= .45:
            return None
        score = result.scores[0] * len(tokens) / (len(tokens)+1)
        words = [w.strip(".,!?") for w in tokenizer.decode(tokens).lower().split()]
        text = " ".join(words).strip()
        if (fragment and len(words) == 1 and confidence >= .90 and result.no_speech_prob < .15
                and score >= -1 and text.isascii() and text.isalpha() and not polarity(text)):
            return text
        if score < -.8 or (confidence < .65 and (score < -.6 or result.no_speech_prob >= .25)):
            return None
        halfway = len(words) // 2
        if (single_script(text, "en") and len(set(text.split())) >= 2
                and get_compression_ratio(text) <= 2.2 and words[:halfway] != words[halfway:]
                and len(words) <= 1 + 5 * len(pcm) / 16000):
            return text
    except Exception:
        logging.getLogger(__name__).exception("English verification unavailable")
    return None


def english_reading(pcm, text):
    with _lock:
        segments, _ = english_model().transcribe(
            pcm.astype(np.float32) / 32768, language="en", beam_size=3, temperature=0.,
            condition_on_previous_text=False, without_timestamps=True)
        segments = list(segments)
    if not segments or any(s.no_speech_prob >= .55 or s.avg_logprob < -.85 or s.compression_ratio > 2.2
                           for s in segments):
        return text
    heard = " ".join(s.text.strip() for s in segments).lower()
    heard = " ".join(w.strip('.,!?') for w in heard.split()).strip()
    if not single_script(heard,"en") or not .65 <= len(heard.split()) / len(text.split()) <= 1.5:
        return text
    common = set(heard.split()) & set(text.lower().split())
    return heard if common else text

def single_script(text, language):
    if language == "hi":
        return all(c.isspace() or ("\u0900" <= c <= "\u097f" and not c.isdecimal()) for c in text)
    return language == "en" and all(c.isspace() or c in "'’" or c.isascii() and c.isalpha() for c in text)


@lru_cache(maxsize=8192)
def weight(word, language):
    if not word:
        return 1.
    return exp(-.36 * max(0., 3.75 - zipf_frequency(word, language)))


def submit_early(fn, *args):
    """Use the same single slot across all languages, with no backlog."""
    if not _slot.acquire(blocking=False):
        return None
    try:
        job = _early.submit(fn, *args)
    except Exception:
        _slot.release()
        logging.exception("Early reading unavailable. Using normal final pass.")
        return None
    job.add_done_callback(lambda _: _slot.release())
    return job


def prepare_reading(stream, pcm, regions, rows, decision):
    """Overlap existing final work with silence, never queue work behind another turn."""
    lang = decision.get("language")
    if (stream.fixed or stream.field or not stream.detect_language
            or len(rows) != 1 or not regions or lang not in {"hi", "en"}):
        return None
    mode = os.getenv("SRAVAANI_" + lang.upper() + "_FINAL")
    tail = {("en", "whisper"): 4000, ("hi", "precision"): 8000}.get((lang, mode))
    end = regions[-1]["end"]
    row = rows[0]
    if (not tail or len(pcm) < end + tail or end > 12*16000
            or row.get("decoder") not in ("multilingual", "language_conditioned")
            or row.get("language") != lang or row.get("context_terms") or row.get("phonetic_conflict")
            or len(row["text"].split()) < 2 or not single_script(row["text"], lang)):
        return None
    # Only these two rescoring paths use immutable audio and no stream caches.
    # The stream may resume or finish while this worker is still running.
    snapshot = SimpleNamespace(fixed=False, field=None, detect_language=True)
    if getattr(stream,"trace",None):
        snapshot.trace, snapshot.base = stream.trace, stream.base
        snapshot.trace_turn = stream.turn_id
        snapshot.trace_state = getattr(stream.caller_audio,"status","off")
        snapshot.route_reason = stream.trace.fallback
    return submit_early(rescore, snapshot, pcm[:end+tail].copy(), regions, rows, decision)


def rescore(stream, pcm, regions, rows, decision):
    lang = decision.get("language")
    if (lang not in ("hi", "en") or not regions or stream.fixed or len(rows) != 1
            or stream.field in STRUCTURED_FIELDS
            or not stream.detect_language or all(r.get("tentative") for r in regions)):
        return rows, decision
    row = rows[0]
    text = row["text"]
    if (row.get("decoder") not in ("multilingual","language_conditioned") or row.get("context_terms")
            or row.get("language") != lang or not single_script(text, lang) or len(text.split()) < 2):
        return rows, decision
    mode = os.getenv("SRAVAANI_" + lang.upper() + "_FINAL", "off")
    if mode not in ("beam", "precision", "whisper"):
        return rows, decision
    try:
        start, end = regions[0]["start"], regions[-1]["end"]
        if end - start > 16000 * 10:
            return rows, decision
        if mode == "whisper":
            if lang != "en" or end - start < 12000:
                return rows, decision
            fn = english_reading
            if getattr(stream,"trace",None):
                fn = stream.trace.call("en reread",[(stream.base+max(0,start-4000),
                    stream.base+min(len(pcm),end+4000))],fn,stream=stream)
            new = fn(pcm[max(0,start-4000):end+4000], text)
            return apply_reading(row, decision, new, "en_whisper")
        if mode == "beam":
            scores = stream.refined.get((max(0, start-2000), min(len(pcm), end+2000), "emissions"))
            if scores is None:
                return rows, decision
            model = stream.model.asr
            allowed = model.allowed["mixed"]
        else:
            from playback.bengali_final import prepare
            resources = prepare()
            if resources is None:
                return rows, decision
            model, allowed, _ = resources
            audio = np.pad(pcm[max(0,start-8000):end+8000], (2560,5120))
            fn = model.emissions
            if getattr(stream,"trace",None):
                fn = stream.trace.call("hi precision",[(stream.base+max(0,start-8000),
                    stream.base+min(len(pcm),end+8000))],fn,stream=stream)
            scores = fn(audio.tobytes())
        ids, weights = compact_frames(scores, allowed, model.blank, alternatives=8)
        pieces = {int(i):model.sp.id_to_piece(int(i)) for i in np.unique(ids)}
        new = prefix_decode(ids, weights, width=12, render=model.sp.decode,
                            pieces=pieces, word_weight=lambda w:weight(w,lang))
        if not single_script(new, lang):
            return rows, decision
        if os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") != "on":
            new = mixed_orthography(new)
        tolerance = int(lang == "hi" and mode == "precision" and len(text.split()) >= 4)
        if (not new or not single_script(new, lang)
                or abs(len(new.split()) - len(text.split())) > tolerance):
            return rows, decision
        return apply_reading(row, decision, new, lang+"_"+mode)
    except Exception:
        logging.getLogger(__name__).exception("Retaining original ASR final")
        return rows, decision
