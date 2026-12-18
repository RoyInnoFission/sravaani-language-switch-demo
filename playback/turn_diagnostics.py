"""Advisory checks for a completed turn, adapted from sayantanIFAI/voicebot."""
from difflib import SequenceMatcher
from functools import lru_cache
import re
import unicodedata

import numpy as np

from detector import RATE

DOCTOR_CUE = re.compile(r"(?<!\w)(?:dr\.?|doctor|ডাক্তার|ডক্টর|डॉक्टर|डाक्टर)(?:\s+|$)", re.IGNORECASE)
_PHONETIC_FOLDS = str.maketrans({"ণ": "ন", "ষ": "স", "শ": "স", "ী": "ি", "ূ": "ু",
                                "व": "ब", "ष": "स", "श": "स", "ण": "न", "ी": "ि", "ू": "ु"})


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("\u200c", "").replace("\u200d", "")
    separated = "".join(ch if ch.isalnum() or unicodedata.category(ch).startswith("M") else " " for ch in text)
    return separated.split()


def name_key(tokens):
    return tuple(re.sub(r"(.)\1+", r"\1", word.translate(_PHONETIC_FOLDS)) for word in tokens)


@lru_cache(maxsize=1)
def doctor_index():
    from playback.asr_events import doctor_directory

    exact, phonetic = {}, {}
    for alias, doctor in doctor_directory().items():
        tokens = tuple(words(alias))
        if len(tokens) >= 2:
            exact.setdefault(tokens, set()).add(doctor)
            phonetic.setdefault(name_key(tokens), set()).add(doctor)
    return exact, phonetic, sorted({len(alias) for alias in exact}, reverse=True)


def doctor_candidates(text, field):
    """Suggest a unique directory match only in a doctor-name context."""
    text = unicodedata.normalize("NFKC", text).casefold()
    starts = ([text] if field == "doctor_name" else
              [text[cue.end():cue.end() + 90] for cue in list(DOCTOR_CUE.finditer(text))[:8]])
    if not starts:
        return []
    exact, phonetic, sizes = doctor_index()
    result = {}
    for start in starts:
        # A title and its name must be in the same phrase.
        tokens = words(re.split(r"[,.!?।;]", start, maxsplit=1)[0])
        phrases = [tuple(tokens[:size]) for size in sizes if len(tokens) >= size]
        for index, lookup in enumerate((exact, phonetic)):
            matches = None
            for phrase in phrases:
                for ending in (phrase, (*phrase[:-1], re.sub(r"(?:ের|কে|বাবু)$", "", phrase[-1]))):
                    names = lookup.get(ending if index == 0 else name_key(ending))
                    if names:
                        matches = names, phrase
                        break
                if matches:
                    break
            if matches:
                names, phrase = matches
                if len(names) == 1:
                    name = next(iter(names))
                    result[name] = {"kind": "doctor_candidate", "name": name, "spoken_form": " ".join(phrase),
                                    "source": "directory_alias" if index == 0 else "directory_phonetic"}
                break
    return list(result.values())


def transcript_evidence(text, raw_text, speech_ms, field):
    """Flag suspicious text using existing CTC output and the expected answer."""
    tokens = words(text[:4096])
    issues = []
    if not tokens:
        issues.append("empty")
    elif field not in {"caller_name", "doctor_name", "phone", "confirmation"}:
        if speech_ms and speech_ms >= 2500 and len(tokens) == 1 and len(tokens[0]) <= 3:
            if tokens[0] not in {"yes", "no", "না", "হ্যাঁ", "हाँ", "नहीं", "जी"}:
                issues.append("fragment")
        if len(tokens) >= 5 and len(set(tokens)) / len(tokens) <= .4:
            issues.append("repetitive")
        if len(tokens) >= 5 and sum(len(token) == 1 for token in tokens) / len(tokens) >= .5:
            issues.append("isolated_characters")
    raw = " ".join(words(raw_text[:4096])) if raw_text else ""
    final = " ".join(tokens)
    agreement = round(100 * SequenceMatcher(None, raw[:768], final[:768]).ratio(), 1) if raw and final else None
    return {"issues": issues, "ctc_variant_agreement_pct": agreement,
            "basis": "raw_and_final_ctc_from_same_pass", "expected_field": field}


def acoustic_quality(samples, frame_data):
    """Score a bounded audio sample using the shared senior-analysis frames."""
    from playback.senior_voice import _db

    frames, energy, active, _, _, _, voiced = frame_data
    if len(frames) < 5:
        return {"status": "insufficient_audio"}
    peak = float(np.max(np.abs(samples)))
    clipped = float(np.mean(np.abs(samples) >= .99))
    level = float(_db(np.mean(frames[active] ** 2))) if active.any() else -120.0
    p10, p90 = np.percentile(energy, (10, 90))
    contrast = float(p90 - p10)
    voice_fraction = float(voiced.sum() / active.sum()) if active.any() else 0.0
    issues = []
    if level < -85:
        issues.append("no_speech")
    else:
        if level < -38 and peak < .08:
            issues.append("too_quiet")
        if contrast < 10 and voice_fraction < .55:
            issues.append("noisy")
        if voice_fraction < .20:
            issues.append("weak_voicing")
        if clipped >= .01:
            issues.append("clipped")
    # Bounded acoustic proxy. The contrast is an energy statistic, since the
    # sampled microphone clip need not contain a clean noise-only reference.
    signal = float(np.clip((level + 55) / 25, 0, 1))
    voicing = float(np.clip(voice_fraction / .45, 0, 1))
    dynamics = max(voicing, float(np.clip(contrast / 20, 0, 1)))
    score = (signal * dynamics) ** .5 * (.4 + .6 * voicing) * (1 - min(clipped * 10, 1))
    return {"status": "evaluated", "intelligibility_score_pct": round(100 * score, 1),
            "speech_level_dbfs": round(level, 1), "energy_contrast_db": round(contrast, 1),
            "voiced_frame_pct": round(100 * voice_fraction, 1), "issues": issues,
            "sample_ms": round(len(samples) * 1000 / RATE), "basis": "sampled_acoustic_heuristic"}


def echo_evidence(samples, first_sample, reference):
    """Find repeatable delayed matches to known playback, independent of device route."""
    if reference is None or first_sample is None or not len(samples):
        return {"status": "reference_unavailable", "detected": None}
    ref_start, ref_pcm = reference
    factor = 4
    rate = RATE // factor
    # Box averaging reduces aliasing before the bounded correlation search.
    mic = samples[:len(samples) // factor * factor].reshape(-1, factor).mean(axis=1)
    ref = np.frombuffer(ref_pcm, dtype="<i2")
    ref = ref[:len(ref) // factor * factor].reshape(-1, factor).mean(axis=1) / 32768
    offset = round((ref_start - first_sample) / factor)
    width = rate // 4
    max_delay = round(.6 * rate)
    scores = []
    for i in range(0, len(ref) - width + 1, width):
        lo, hi = max(0, offset + i), min(len(mic) - width, offset + i + max_delay)
        if hi - lo < rate // 25:
            continue
        template = ref[i:i + width]
        template = template - template.mean()
        energy = float(np.dot(template, template))
        if energy < .000025 * width:
            continue
        window = mic[lo:hi + width].astype(np.float64)
        sums = np.r_[0., np.cumsum(window)]
        squares = np.r_[0., np.cumsum(window ** 2)]
        variance = squares[width:] - squares[:-width] - (sums[width:] - sums[:-width]) ** 2 / width
        corr = np.abs(np.correlate(window, template, mode="valid")) / np.sqrt(energy * np.maximum(variance, 1e-9))
        best = int(corr.argmax())
        scores.append((float(min(1, corr[best])), lo + best - offset - i))
    if len(scores) < 2:
        return {"status": "insufficient_reference", "detected": None}
    agreeing = [(min(a, b), (delay_a + delay_b) / 2)
                for i, (a, delay_a) in enumerate(scores) for b, delay_b in scores[i + 1:]
                if abs(delay_a - delay_b) <= rate * .020 and min(a, b) >= .45]
    if not agreeing:
        strongest = max(score for score, _ in scores)
        return {"status": "evaluated", "detected": False if strongest < .30 else None,
                "correlation": round(strongest, 3)}
    score, delay = max(agreeing)
    return {"status": "evaluated", "detected": True, "correlation": round(score, 3),
            "delay_ms": round(delay * 1000 / rate, 1)}
