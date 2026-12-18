"""Approximate Roman Bangla from finalized Bengali spelling, using the offline bn voice."""
import ctypes
from functools import lru_cache
import os
import re
import threading
import unicodedata

import espeakng_loader


WORDS = re.compile(r"[\u0981-\u09e3\u09f0\u09f1]+(?:[\u200c\u200d][\u0981-\u09e3\u09f0\u09f1]+)*")
# Reviewed readings retain vowels that the bn voice drops in these spellings.
READINGS = {
    "প্রিয়াঙ্কা": "priyangka", "প্রিয়ঙ্কা": "priyongka", "ময়ূর": "moyur",
    "পূর্ণিয়া": "purniya", "সাড়ে": "sare", "বাড়ি": "bari", "গাড়ি": "gari",
    "হয়ে": "hoye", "পেয়ে": "peye", "পাওয়া": "pawa", "নেওয়া": "newa",
    "দেওয়া": "dewa", "বিষয়ে": "bishoye", "প্রসাদ": "proshad",
    "শঙ্করপ্রসাদ": "shongkorproshad",
}
LETTERS = {
    "অ":"o", "আ":"a", "ই":"i", "ঈ":"i", "উ":"u", "ঊ":"u",
    "ঋ":"ri", "এ":"e", "ঐ":"oi", "ও":"o", "ঔ":"ou",
    "ক":"ko", "খ":"kho", "গ":"go", "ঘ":"gho", "ঙ":"ngo",
    "চ":"cho", "ছ":"chho", "জ":"jo", "ঝ":"jho", "ঞ":"nyo",
    "ট":"to", "ঠ":"tho", "ড":"do", "ঢ":"dho", "ণ":"no",
    "ত":"to", "থ":"tho", "দ":"do", "ধ":"dho", "ন":"no",
    "প":"po", "ফ":"fo", "ব":"bo", "ভ":"bho", "ম":"mo",
    "য":"yo", "র":"ro", "ল":"lo", "শ":"sho", "ষ":"sho", "স":"so", "হ":"ho",
}
LOCK = threading.Lock()  # eSpeak's selected voice and returned string are process-global.
ROMAN = {"ɔ":"o", "ə":"o", "æ":"ae", "ɛ":"e", "ɪ":"i", "ʊ":"u", "ŋ":"ng",
         "ɲ":"ny", "ɾ":"r", "ɽ":"r", "r.":"r", "ɡ":"g", "ʃ":"sh", "ʂ":"sh",
         "tʃ":"ch", "c":"ch", "dʒ":"j", "ɟ":"j", "ʒ":"zh", "j":"y",
         "ʈ":"t", "ɖ":"d", "ɳ":"n", "ɦ":"h", "ɸ":"f", "β":"b", "ʰ":"h",
         "̃":"n", "ˈ":"", "ˌ":"", "ː":"", "̪":""}
PHONES = re.compile("|".join(map(re.escape, sorted(ROMAN, key=len, reverse=True))))


@lru_cache(maxsize=1)
def _engine():
    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
    lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
    if lib.espeak_Initialize(2, 0, os.fsencode(espeakng_loader.get_data_path()), 0) <= 0:
        raise RuntimeError("Could not initialize the Bengali pronunciation engine")
    if lib.espeak_SetVoiceByName(b"bn") != 0:
        raise RuntimeError("Bengali pronunciation voice unavailable")
    return lib


def roman_bangla(text, *, readings=None):
    """Return a reading for mixed text, or None when there are no Bengali words."""
    if not WORDS.search(text):
        return None
    if readings is None:
        readings = {}
    with LOCK:
        engine = _engine()
        def read(match):
            word = match.group()
            if word not in readings:
                spelling = unicodedata.normalize("NFC", word).replace("\u200d","").replace("\u200c","")
                spelling = spelling.translate(str.maketrans({"ৰ": "র", "ৱ": "ব"}))
                reading = READINGS.get(spelling, LETTERS.get(spelling))
                if reading is not None:
                    readings[word] = reading
                    return reading
                # The bn voice drops final য়ে after ি (নিয়ে → ni).
                # Pronounce the stem with its ি and render the written glide.
                ending = ""
                if spelling.endswith("ি\u09af\u09bcে"):
                    spelling = spelling[:-3]
                    ending = "ye"
                # Noninitial ন্য with an inherent vowel commonly reads as ন্নো.
                spelling = re.sub(r"(?<=[অ-হা-ৌ])ন্য(?![ািীুূৃেৈোৌ্])", "ন্নো", spelling)
                cursor = ctypes.c_char_p(spelling.encode("utf8"))
                pieces = []
                while cursor.value:
                    # UTF-8 input, IPA output, vertical bars delimiting phonemes.
                    raw = engine.espeak_TextToPhonemes(ctypes.byref(cursor), 1, 2 | (ord("|") << 8))
                    if raw:
                        pieces.extend(raw.decode("utf8").split("|"))
                readings[word] = "".join(PHONES.sub(lambda m: ROMAN[m[0]], p) for p in pieces) + ending
            return readings[word]
        return WORDS.sub(read, text)


def join_roman_bangla(spans):
    if not any(span.get("roman_bangla") for span in spans):
        return None
    return " ".join(span.get("roman_bangla") or span["text"] for span in spans)
