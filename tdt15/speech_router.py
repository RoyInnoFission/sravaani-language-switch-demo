"""Language-aware SraVaani 1.5 speech layer. Input is audio + language + task only."""

import re, time, json, unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
import numpy as np
from .number_engine import ROOT, MODEL, Encoder, session
from .number_search import Search, normalize
from .context_bias import context, roster_spacing
from .build_context import EXTRA
from .language_policy import allowed_piece

PROFILES = json.loads((ROOT / "number_profiles.json").read_text(encoding="utf8"))
TOKENS = [
    line.rsplit(" ", 1)[0]
    for line in (MODEL / "tokens.txt").read_text(encoding="utf8").splitlines()
]
BLANK = TOKENS.index("<blk>")
assert BLANK == 16384 and len(TOKENS) == 16385


def reading_key(text):
    """Normalize separators only. Never join two unrelated spoken numbers."""
    text = normalize(text).strip(" .,!?:;।॥…")
    text = re.sub(r"(?<=[^\W\d_])[-‐‑–](?=[^\W\d_])", " ", text)
    return " ".join(text.split())


def reading_index(config):
    readings = {}
    for i, word in enumerate(config["words"]):
        forms = [word]
        for key in ("aliases", "reading_aliases"):
            forms.extend(config.get(key, {}).get(str(i), []))
        for form in forms:
            k = reading_key(form)
            if not k or readings.setdefault(k, i) != i:
                raise ValueError("Ambiguous number reading " + form)
            if config["script"] == "LATIN" and k.isascii() and " " in k:
                if readings.setdefault(k.replace(" ", ""), i) != i:
                    raise ValueError("Ambiguous compact number reading " + form)
    return readings


READINGS = {}
for lang, config in PROFILES.items():
    if len(config["words"]) != 101 or len(set(config["words"])) != 101:
        raise ValueError(f"Expected canonical words from 0 through 100 for {lang}")
    if config.get("check_readings"):
        READINGS[lang] = reading_index(config)


@lru_cache(None)
def excluded(lang):
    if lang == "trilingual":
        return np.asarray(
            sorted(set.intersection(*(set(excluded(k)) for k in ("bn", "hi", "en")))),
            dtype=np.int32,
        )
    alphabet = PROFILES[lang]["script"]

    def allow(ch):
        return (
            ch in "▁ .,!?'-।"
            or ch in "0123456789"
            or (unicodedata.name(ch, "").startswith(alphabet + " ") and ch not in "ৰৱ")
        )

    return np.array(
        [i for i, s in enumerate(TOKENS[:-1]) if not s or not all(map(allow, s))],
        dtype=np.int32,
    )


class OpenDecoder:
    """Unrestricted competing hypothesis or explicit script selection for free speech."""

    def __init__(self):
        self.predict = session("decoder")
        self.join = session("joiner")
        self.context = context()
        self.number_search = {}

    def decode(self, z, lang=None, times=None):
        state = cell = np.zeros((1, 1, 640), np.float32)
        new = True
        prev = BLANK
        t = 0
        ids = []
        while t < len(z) and len(ids) < max(16, len(z) * 3):
            if new:
                d, _, state, cell = self.predict.run(
                    None,
                    {
                        "targets": np.array([[prev]], np.int32),
                        "target_length": np.ones(1, np.int32),
                        "states.1": state,
                        "states_c_in": cell,
                    },
                )
            y = self.join.run(
                None, {"encoder_outputs": z[t][None, :, None], "decoder_outputs": d}
            )[0].ravel()
            if lang:
                y[excluded(lang)] = -np.inf
                if ids:
                    self.context.apply(y, ids)
            idx = int(y[: BLANK + 1].argmax())
            dt = int(y[BLANK + 1 :].argmax())
            new = idx != BLANK
            if new:
                ids.append(idx)
                if times is not None:
                    times.append((t, idx))
                prev = idx
            else:
                dt = max(1, dt)
            t += dt
        raw = "".join(TOKENS[i] for i in ids)
        text = " ".join(raw.replace("▁", " ").split())
        # The private number hypothesis stays multilingual. Timed drafts use
        # the actual emitted pieces so their offsets stay aligned with the audio.
        if lang is None or times is not None:
            return text
        selected = None if lang == "trilingual" else lang
        if not allowed_piece(text, selected):
            return ""
        name = roster_spacing(text)
        if name != text and allowed_piece(name, selected):
            return name
        return self._short_number(z, text, selected)

    def _short_number(self, z, text, lang):
        # Only rescore short, number-like speech. Never replace a substring in a sentence.
        if len(z) > 32:
            return text
        key = reading_key(text)
        if not key or key.isdecimal() or key in KNOWN:
            return text
        # A split ASR spelling is a cue for rescoring, never evidence of a value.
        split = " " in key
        if split and (
            len(key.split()) != 2 or any(part in KNOWN for part in key.split())
        ):
            return text
        sig = signature(key)
        if len(sig) < 3:
            return text
        best = []
        for code in (lang,) if lang else ("bn", "hi", "en"):
            candidates = NUMBER_SIGNATURES[code].get(sig, set())
            if split and len(sig) >= 4 and sig[-1] in sig[:-1]:
                candidates = candidates | NUMBER_SIGNATURES[code].get(sig[:-1], set())
            if not candidates:
                continue
            if code not in self.number_search:
                self.number_search[code] = Search(code)
            search = self.number_search[code]
            n, strength, gap, empty = search.rank(z)
            if n < 10 or strength < -2.5 or gap < 2 or strength - empty < 1:
                continue
            if n not in candidates:
                continue
            word = search.words[n]
            if allowed_piece(word, lang):
                best.append(word)
        return best[0] if len(best) == 1 else text


# Secondary evidence only. Never let a phonetic guess select the value.
GROUPS = [
    "কখक़कखᱠkq",
    "গঘगघᱜg",
    "ঙংङंঁँ",
    "চছचछᱪc",
    "জঝযजझᱡj",
    "টঠতথटठतथᱴᱛt",
    "ডঢদধडढदधᱰᱫd",
    "ণনণणनᱱn",
    "পফपफᱯpf",
    "বভवबभᱵvb",
    "মमᱢm",
    "রৰড়ঢ়रड़ᱨr",
    "লलळᱞl",
    "ষশসसशषᱥs",
    "হहᱦh",
]
SOUNDS = {ch: chr(65 + i) for i, g in enumerate(GROUPS) for ch in g}


def signature(s):
    key = "".join(SOUNDS.get(c, "") for c in normalize(s))
    return re.sub(r"(.)\1+", r"\1", key)


KNOWN = set()
NUMBER_SIGNATURES = {}
for code, profile in PROFILES.items():
    index = reading_index(profile)
    KNOWN.update(index)
    for number, variants in EXTRA[code].items():
        for variant in variants:
            index.setdefault(reading_key(variant), number)
    NUMBER_SIGNATURES[code] = {}
    for spelling, value in index.items():
        NUMBER_SIGNATURES[code].setdefault(signature(spelling), set()).add(value)


def supports(lang, n, raw):
    if not raw:
        return False
    candidates = [
        PROFILES[lang]["words"][n],
        *PROFILES[lang]["aliases"].get(str(n), []),
    ]
    if lang == "bn":
        candidates.append(PROFILES["hi"]["words"][n])
    if any(normalize(raw) == normalize(s) for s in candidates):
        return True
    a = signature(raw)
    if len(a) < 2:
        return False
    for spelling in candidates:
        b = signature(spelling)
        if len(b) >= 2 and a[0] == b[0] and SequenceMatcher(None, a, b).ratio() >= 0.8:
            return True
    return False


def decide(language, rank, raw):
    value, strength, gap, empty = rank
    profile = PROFILES[language]
    if value == 0:
        return "outside_range"
    known = None
    if language in READINGS:
        raw = reading_key(raw)
        known = READINGS[language].get(raw)
        if known is not None and known != value:
            return "conflicting_number"
        if known is None and " " in raw:
            return "multiple_words"
        if not raw.isdecimal() and any(ch.isdecimal() for ch in raw):
            return "conflicting_digits"
    elif len(raw.split()) > 1:
        if language == "bn" or normalize(raw) != normalize(profile["words"][value]):
            return "multiple_words"
    if raw.isdecimal() and (len(raw) > 3 or int(raw) != value):
        return "conflicting_digits"
    if strength - empty < -4.5:
        return "uncertain"
    if strength < -7 or gap < 0.35:
        return "uncertain"
    if strength >= -3.5 and gap >= 1 or strength >= 0 and gap >= 0.5:
        return "ok"
    digit_match = language in READINGS and raw.isdecimal()
    if (known == value or digit_match or supports(language, value, raw)) and (
        gap >= 1.5 or strength >= -6.5
    ):
        return "ok"
    return "uncertain"


def signal_ok(x):
    if len(x) < 2400 or not np.all(np.isfinite(x)):
        return False
    frames = x[: len(x) // 160 * 160].reshape(-1, 160)
    rms = frames.std(axis=1)
    peak = np.max(rms)
    return peak > 0.001 and np.sum(rms > max(0.0007, 0.065 * peak)) >= 7


class Recognizer:
    """A single immutable encoder per service. No prompt IDs or references are accepted."""

    def __init__(self, threads=4):
        self.encoder = Encoder(threads)
        self.open = OpenDecoder()
        self.search = self.open.number_search
        self.prepare("bn")

    def prepare(self, lang):
        if lang not in PROFILES:
            raise ValueError("Unknown language")
        if lang not in self.search:
            self.search[lang] = Search(lang)
        return self.search[lang]

    def decode(self, samples, language="bn", mode="number"):
        start = time.perf_counter()
        if mode not in ("number", "fast", "speech") or language not in PROFILES:
            raise ValueError("Invalid recognition mode")
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError("Only mono audio is supported")

        def result(status, text="", value=None, **details):
            return dict(
                language=language,
                mode=mode,
                status=status,
                text=text,
                value=value,
                elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
                **details,
            )

        if not signal_ok(x):
            return result("no_speech")
        if mode != "speech" and len(x) > 16000 * 3:
            return result("too_long")
        if len(x) > 16000 * 15:
            return result("too_long")
        # Quiet clips can fall into the log-mel energy floor. Keep the signal
        # guard above and both confidence checks, and use the same gain on
        # both passes. Bengali retains its existing audio handling.
        if mode != "speech" and language in READINGS:
            peak = float(np.max(np.abs(x)))
            if 0 < peak < 0.01:
                x = x * min(32.0, 0.16 / peak)
        z = self.encoder(x)
        if mode == "speech":
            text = self.open.decode(z, language)
            return result("ok" if text else "uncertain", text)
        free = self.open.decode(z)
        d = self.prepare(language)
        rank = d.rank(z)
        outcome = decide(language, rank, free)
        n = rank[0]
        details = dict(margin=round(rank[2], 2), score=round(rank[1], 2))
        if outcome != "ok":
            return result(outcome, **details)
        if mode == "number":
            # Change the frame alignment by one quarter of the encoder stride.
            # A plausible competing number warrants confirmation, never automatic replacement.
            second = d.rank(self.encoder(np.pad(x, (320, 0))))
            if n != second[0] and second[2] >= 1 and second[1] >= -7:
                return result("unstable", **details)
        return result("ok", d.words[n], n, **details)
