"""Written script policy for SraVaani 1.5. No audio or speaker features."""

from functools import lru_cache
import unicodedata as ud

LANGUAGES = frozenset(("bn", "en", "hi"))
NEUTRAL = "▁ .,!?'-।॥…:;’0123456789"


@lru_cache(None)
def script(c):
    if c in NEUTRAL:
        return ""
    if c.isascii() and c.isalpha():
        return "en"
    if c in "ৰৱळऴॿॻॼॾ":
        return None
    name = ud.name(c, "")
    if ud.category(c)[0] in "LMN":
        if name.startswith("BENGALI "):
            return "bn"
        if name.startswith("DEVANAGARI "):
            return "hi"
    return None


def allowed_piece(piece, lang=None):
    return bool(piece) and all(
        script(c) == "" or script(c) in (LANGUAGES if lang is None else {lang})
        for c in piece
    )
