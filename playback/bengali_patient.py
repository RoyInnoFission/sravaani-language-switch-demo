"""Bengali name evidence adapted from Vaani ASR_enhancements b2b83b0."""
import re
import unicodedata

from . import bn_name_grammar as grammar
from . import bn_phonetics as phonetics
from .bengali_compounds import same_compound

RETRY = "নামটা ঠিক বুঝতে পারিনি। পুরো নামটা একটু ধীরে বলবেন, অথবা ইংরেজি অক্ষরে বানান করে বলবেন?"
BOUNDARY_RETRY = ("নামের কোন অংশ একসঙ্গে লিখব বুঝতে পারিনি। "
                  "পুরো নামটা বলবেন? যেখানে ফাঁক হবে সেখানে একটু থামবেন।")
_PREFIX = re.compile(r"^(?:(?:আমার|রোগীর|পেশেন্টের) )?নাম(?:টা)?(?: হল| হলো| হচ্ছে)?[ :,]+")
_BLOCK = set(unicodedata.normalize("NFC", "না নয় নই স্যার ম্যাডাম ডাক্তারকে দাদা বাবু শ্রী শ্রীমতী আর ও অথবা এবং ডাক্তার ডাক্তারবাবু ডক্টর জন্য চাই বলছি নাম আমার আমি রোগী রোগীর বদলে ভুল ঠিক বয়স ফোন বুকিং করুন থাকি থেকে বাড়ি কলকাতা মালদা বালুরঘাট গঙ্গারামপুর").split())


def clean(text):
    return " ".join(phonetics.normalize(text).strip(" ।.,!?").split())


def span(text):
    """Keep literal components. Strip case endings only in an explicit beneficiary phrase."""
    raw = clean(text)
    # Only remove a correction marker when followed by an explicit name label.
    corrected = re.sub(r"^(?:না[ ,]+){1,3}", "", raw)
    value = _PREFIX.sub("", corrected if _PREFIX.match(corrected) else raw)
    if value.endswith(" বলছি"):
        value = value.removeprefix("আমি ").removesuffix(" বলছি")
    elif value.endswith((" জন্য", " জন্যে", " নামে", " পক্ষে")):
        stem = value.rsplit(" ", 1)[0]
        # Never strip a final র from e.g. সরকার or কুমার in isolation.
        match = re.fullmatch(r"(.+?)(?:[ -]?এর|-র|ের|(?<=[ািীুূেৈোৌ])র)", stem)
        if not match:
            return None
        value = match[1].rstrip("- ")
    parts = value.replace("-", " ").split()
    if value.count("-") > 1 or ("-" in value and not re.search(r"[অ-ৣ]-[অ-হ]", value)):
        return None
    if not 2 <= len(parts) <= 4 or _BLOCK.intersection(parts):
        return None
    if any((not re.fullmatch(r"[অ-হড়ঢ়য়][\u0980-\u09ff]+", w)
            and not (w == "জ" and i == 1 and parts[0].endswith("ঃ") and len(parts) >= 3))
           or any(unicodedata.category(c)[0] not in "LM" for c in w) for i, w in enumerate(parts)):
        return None
    return value


def sound(value):
    return phonetics.sound(clean(value))


def broken_script(text):
    return any(re.search("[a-zA-Z]", w) and re.search("[অ-৿]", w) for w in text.split())


def _ask(reason, prompt=RETRY):
    return {"status": "clarify", "reason": reason, "clarify": prompt}


def _compare(text, value, other, replay):
    alternate = span(other)
    if not alternate:
        return _ask("unclear_replay")
    if alternate == value:
        return {"status": "consistent", "name": value}
    if alternate.split()[-1] != value.split()[-1]:
        return _ask("surname_conflict")
    if same_compound(value, alternate) or grammar.boundary(value, alternate):
        return _ask("compound_boundary", BOUNDARY_RETRY)
    evidence = grammar.evidence(value, alternate, sound)
    if evidence == "replay" and _PREFIX.match(clean(text)):
        if replay(4000) == clean(text):
            return {"status": "grammar_corroborated", "name": value}
    if evidence == "spelling" or phonetics.ambiguous_short_vowel(value, alternate):
        return _ask("spelling_conflict")
    if sound(value) == sound(alternate):
        return {"status": "consistent_sound", "name": value}
    if phonetics.near_given(value, alternate):
        return _ask("phonetic_variant")
    return _ask("conflict")


def review(text, pcm, model, *, field=None):
    """Check a final name only. Never change the source transcript or select an identity."""
    if not text or field not in (None, "patient_name", "caller_name"):
        return None
    if field is None and not _PREFIX.match(text.strip()):
        return None
    if not re.search("[অ-৿]", text):
        return None
    value = span(text)
    mixed = broken_script(text)
    if not value and not mixed:
        return _ask("unclear_name") if field else None
    if not 3200 <= len(pcm) <= 80000:
        return _ask("unverified")

    def replay(padding):
        pad = bytes(padding)
        audio = pad + pcm.tobytes() + pad
        if hasattr(type(model), "utterance"):
            return clean(model.utterance(audio, "bn", None)["text"])
        return clean(model.asr.transcribe(audio, "bn"))

    try:
        other = replay(16000)
        if mixed:
            # A repaired token needs a literal anchor and two matching replays.
            words, parts = clean(text).split(), other.split()
            if (2 <= len(words) == len(parts) <= 4 and span(other)
                    and any(a == b and not broken_script(a) and a not in _BLOCK
                            for a, b in zip(words, parts))
                    and all(a == b or broken_script(a) for a, b in zip(words, parts))
                    and replay(8000) == other):
                return {"status": "recovered_script", "name": span(other)}
            return _ask("mixed_script")
        return _compare(text, value, other, replay)
    except (OSError, RuntimeError, ValueError):
        return _ask("replay_unavailable")
