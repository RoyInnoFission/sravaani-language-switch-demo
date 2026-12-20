"""Separate written script statistics from evidence for changing a conversation."""
from math import sqrt
import os
import re
import unicodedata

from playback.english_spellings import ENGLISH_SPELLINGS

LANGUAGES = ("bn", "hi", "en")


def normalized(text):
    return unicodedata.normalize("NFC", text.casefold().replace("\u200c", "").replace("\u200d", ""))


# These words still reach the dialogue verbatim, including negative answers.
NEUTRAL = frozenset(normalized("""
    yes yeah yep yup ye ya nah no nope ok okay sure right ji jee nahi nahin achha acha
    uh um ah er hmm hm mm huh ha han haan naa
    हाँ हा हां हाँजी हांजी जी ना नहीं नही न ओके अच्छा ह्म्म हम्म अह आ यस येस नो
    হ্যাঁ হ্য়াঁ হ্যা হা হাঁ হান হ্যাঁজি জি জী না নাহ নয় নেহি নাহি ওকে আচ্ছা হুম উম আহ ইয়েস নো
""").split())
SOUND = re.compile(r"h+a+[nh]*|n+a+h*|h*m+|u+[hm]+|o+k+|[हহ][ाা]+[ँंঁং]*|[नন][ाা]+")
ACK_PAIR = {("ठीक", "है"), ("ঠিক", "আছে"), ("all", "right")}


def tokens(text):
    """Classify written words by script. Numbers, mixed-script words and symbols abstain."""
    separated = "".join(" " if unicodedata.category(c)[0] in ("P", "S") and c not in ("'", "’") else c
                        for c in text)
    for token in separated.split():
        if (os.getenv("SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE") != "on" and
                unicodedata.normalize("NFC", token) in ENGLISH_SPELLINGS):
            yield token, "en"
            continue
        letters = [c for c in token if c.isalpha()]
        if not letters:
            if any(c.isdecimal() for c in token):
                yield token, "unknown"
            continue
        scripts = set()
        for char in letters:
            name = unicodedata.name(char, "")
            scripts.add(next((lang for script, lang in (("BENGALI", "bn"), ("DEVANAGARI", "hi"), ("LATIN", "en"))
                              if script in name), "unknown"))
        yield token, scripts.pop() if len(scripts) == 1 else "unknown"


def word_languages(text):
    return (label for _, label in tokens(text))


def informative(pairs):
    previous = None
    for word, label in pairs:
        if previous:
            if (previous[0], word) in ACK_PAIR:
                previous = None
                continue
            yield previous
            previous = None
        if label == "unknown" or word in NEUTRAL or SOUND.fullmatch(word):
            continue
        if len(word) == 1 and word not in ("i", "a"):
            continue
        if word in ("ठीक", "ঠিক", "all"):
            previous = word, label
        else:
            yield word, label
    if previous:
        yield previous


# Grammar cues in the other script. Never synthesize a transcript from these.
MARKERS = {
    "hi": {"আপ": "आप", "আপকো": "आपको", "আপকা": "आपका", "আপকি": "आपकी",
           "মুঝে": "मुझे", "মুঝকো": "मुझको", "মেরা": "मेरा", "মেরি": "मेरी",
           "ক্যা": "क्या", "কেয়া": "क्या", "হ্যায়": "है", "হে": "है",
           "চাহিয়ে": "चाहिए", "করনা": "करना", "নহি": "नहीं", "নেহি": "नहीं",
           "কাইসে": "कैसे", "ক্যায়সে": "कैसे", "কেসে": "कैसे", "কহাঁ": "कहाँ",
           "বতাইয়ে": "बताइए", "আপকে": "आपके", "মেরে": "मेरे",
           "হুঁ": "हूँ", "হ্যায়ঁ": "हैं", "ক্যায়া": "क्या", "করেঙ্গে": "करेंगे"},
    "bn": {"आमि": "আমি", "आमी": "আমি", "आमार": "আমার", "आमाके": "আমাকে",
           "आपनि": "আপনি", "आपनी": "আপনি", "तोमार": "তোমার", "तुमि": "তুমি",
           "आछे": "আছে", "चाइ": "চাই", "कोरते": "করতে", "कोथाय": "কোথায়",
           "बोलुन": "বলুন", "होबे": "হবে", "जाबो": "যাবো"},
}
MARKERS = {lang: {normalized(k): normalized(v) for k, v in terms.items()}
           for lang, terms in MARKERS.items()}


def phonetic_match(text):
    """Require two different cues in one script, excluding actual code mixing."""
    words = normalized(text).split()
    if len(words) < 2:
        return None
    for target, markers in MARKERS.items():
        hits = {markers[w.strip("।.,!?")] for w in words if w.strip("।.,!?") in markers}
        if len(hits) >= 2 and set(word_languages(text)) - {"unknown"} == ({"bn"} if target == "hi" else {"hi"}):
            return target, hits
    return None


def confirmed_reading(match, original, candidate):
    target, hits = match
    if (set(word_languages(candidate)) != {target} or any(c.isdigit() for c in original + candidate)
            or len(original.split()) != len(candidate.split())):
        return False
    words = [normalized(w) for w, _ in tokens(candidate)]
    source = [normalized(w) for w, _ in tokens(original)]
    protected = {"হ্যাঁ", "হ্যা", "না", "নেহি", "নহি", "মত", "नहीं", "नही", "ना", "मत"}
    if len(source) != len(words) or not hits.issubset(words) or protected.intersection(words + source):
        return False
    # Both Indic blocks have corresponding consonants at the same offsets.
    # Normalize a nasal before a labial and the two spellings of the retroflex flap.
    def consonants(word):
        word = re.sub("ं(?=[प-भ])", "म", word)
        word = re.sub("ং(?=[প-ভ])", "ম", word)
        word = word.replace("ढ़", "ड़").replace("ঢ়", "ড়")
        return [ord(c) % 128 for c in word if 0x15 <= ord(c) % 128 <= 0x39]

    for before, after in zip(source, words):
        if before in ("হাঁ", "हाँ", "हां") or after in ("হাঁ", "हाँ", "हां"):
            if {before, after} not in ({"হাঁ", "हाँ"}, {"হাঁ", "हां"}):
                return False
        elif before in MARKERS[target]:
            if MARKERS[target][before] != after:
                return False
        elif not consonants(before) or consonants(before) != consonants(after):
            return False
    return True


def decide(rows, incumbent=None, *, speech_ms=None):
    pairs = [(normalized(word), lang) for row in rows for word, lang in tokens(row["text"])]
    counts = dict.fromkeys((*LANGUAGES, "unknown"), 0)
    for _, lang in pairs:
        counts[lang] += 1
    total = len(pairs)
    ranked = sorted(dict.fromkeys(lang for _, lang in pairs if lang in LANGUAGES),
                    key=lambda lang: (-counts[lang], lang != incumbent))
    leader = ranked[0] if ranked else None
    best = counts[leader] if leader else 0
    second = counts[ranked[1]] if len(ranked) > 1 else 0
    needed = (best + second + sqrt(best)) / 2

    content = list(informative(pairs))
    votes = {lang: len({w for w, label in content if label == lang}) for lang in ranked}
    order = sorted(ranked, key=lambda lang: (-votes[lang], lang != incumbent))
    candidate = order[0] if content else None
    support = votes.get(candidate, 0)
    runner = votes[order[1]] if len(order) > 1 else 0
    # Short, mixed or repetitive speech warrants another independent word.
    # Two 480 ms acoustic steps. Ignore trailing silence and repeated fragments.
    fragments = sum(len(w) == 1 and w not in ("i", "a") for w, _ in pairs)
    weak = ((speech_ms is not None and speech_ms < 960) or runner
            or len(content) + fragments >= 2 * sum(votes.values()))
    minimum = 3 if weak else 2
    if not content:
        reason = "neutral"
    elif any(phonetic_match(row["text"]) for row in rows):
        reason = "phonetic_conflict"
    elif support < minimum:
        reason = "insufficient_words"
    elif support - runner < sqrt(support):
        reason = "mixed"
    else:
        reason = "supported"
    clear = reason == "supported"
    language = candidate if clear else incumbent or candidate
    if not leader or (not incumbent and reason == "phonetic_conflict"):
        language = None
    return {"language": language, "leader": leader, "counts": counts, "words": total,
            "percent": {key: round(100 * value / total, 2) if total else 0 for key, value in counts.items()},
            "score_pct": round(100 * best / total, 2) if total else 0,
            "threshold_pct": round(100 * needed / total, 2) if total else None,
            "switch_candidate": candidate, "switch_words": support, "switch_min_words": minimum,
            "switch_reason": reason, "decisive": clear}
