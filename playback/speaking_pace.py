"""Bounded, call-local timing estimates. Only accepted speech updates the history."""
import re
from dataclasses import dataclass
from unicodedata import normalize

import numpy as np

from playback.turn_endpoint import (COMPLETE_WAIT_MS, CONTINUATIONS, DANGLING_OBJECTS,
                                    HESITATIONS, HOLD_FLOOR, SHORT_REPLIES, UNFINISHED_PHRASES)

THINKING = HOLD_FLOOR + (
    "let me think", "let me see", "give me a second", "just a moment", "i'm thinking",
    "i am thinking", "im thinking", "i was thinking", "give me a moment", "let me remember",
    "let me check", "let me recall", "give me a minute", "just a second",
    "একটু ভাবি", "একটু ভাবতে দিন", "একটু সময় দিন", "ভাবছি", "একটু দাঁড়ান",
    "একটু দেখি", "একটু চিন্তা করি", "মনে করছি", "ভাবতে দাও", "ভাবতে দিন",
    "सोचने दीजिए", "सोचने दो", "एक पल", "सोच रहा हूँ", "सोच रही हूँ", "ज़रा रुकिए",
    "सोच रहा हूं", "सोच रही हूं", "सोचता हूँ", "सोचती हूँ", "एक मिनट रुकिए",
)
OPEN = UNFINISHED_PHRASES + (
    "i was wondering", "what i want", "what i need", "i would", "i'd like", "if i could",
    "আমি চাই", "আমি চাচ্ছি", "আমি ভাবছিলাম", "আমি বলতে", "আমি বলতে চাই",
    "मैं चाहता हूँ कि", "मैं चाहती हूँ कि", "मैं सोच रहा था", "मैं सोच रही थी",
)
FILLERS = HESITATIONS | {"umm", "uhh", "er", "ummm", "মানে", "ইয়ে", "উম্ম", "আসলে",
                         "मतलब", "उम", "अं"}
# A held vowel or hum often changes spelling with the length of the pause.
# Avoid treating a lone article or the Hindi verb ending "हूँ" as a hum.
FILLED_PAUSE = re.compile(
    r"(?:u+h+|u+m+|e+rm*|a+h+|h+m+|m{2,}|হুম(?:্ম)*|উম(?:্ম)*|আহ+|"
    r"हु?म्(?:म(?:्म)*)?|[अउआ]म्(?:म(?:्म)*)?|म्म(?:्म)*|अह+)"
)
ACKNOWLEDGMENTS = SHORT_REPLIES | {"yeah", "yep", "ok", "okay", "right", "sure", "thanks",
                                   "ঠিক", "আচ্ছা", "ওকে", "ইয়েস", "धन्यवाद", "ठीक", "अच्छा", "ओके", "यस"}


def filled_pause(word):
    return word in FILLERS or bool(FILLED_PAUSE.fullmatch(word))


def held_sound(pcm):
    """Check the last voiced burst at 16 kHz. This cannot establish speech on its own."""
    if len(pcm) < 2048:
        return None
    # 32 ms frames, 16 ms apart. Discard DC and quiet edges before
    # comparing voicing and the spectral envelope across the syllable.
    frames = np.lib.stride_tricks.sliding_window_view(pcm[-7680:].astype(float), 512)[::256]
    frames = frames - frames.mean(axis=1, keepdims=True)
    power = np.mean(frames**2, axis=1)
    if power.max() < 32**2:
        return None
    active = frames[power >= .02 * power.max()]
    spectrum = abs(np.fft.rfft(active * np.hanning(512), n=1024))**2
    corr = np.fft.irfft(spectrum)
    voiced = corr[:, 40:210].max(axis=1) > .25 * corr[:, 0]
    if voiced.sum() < max(7, .8 * len(active)):
        return None
    bands = np.sqrt(spectrum[voiced, :256].reshape(-1, 16, 16).sum(axis=2))
    shape = bands / np.maximum(1., np.linalg.norm(bands, axis=1, keepdims=True))
    # Reject a pure tone and sounds with rapidly changing articulation.
    if np.mean(shape.max(axis=1)**2) > .99 or np.linalg.norm(shape.mean(axis=0)) < .95:
        return None
    return "hum" if np.mean(np.sum(shape[:, :2]**2, axis=1)) >= .80 else "vowel"


QUICK_END_MS = 720
BN_QUICK_MS = 640
BN_QUESTIONS = frozenset(normalize("NFC", "কি কী কেন কত কখন কে কার কোথায় কিভাবে কীভাবে কোন কবে কেমন").split())
BN_VERBS = frozenset(normalize("NFC", "করে করেছে করেছো হয় হয়েছে যায় আছে ছিল থাকবে লাগে হবে পারে পারেন").split())
# These words often introduce the next phrase even with falling intonation.
BN_OPEN = frozenset(normalize("NFC",
    "যেন যখন যেহেতু যতক্ষণ যতদিন যিনি যাদের যেটা যাতে অর্থাৎ কারণ এজন্য নাকি "
    "আমরা তুমি তোমরা তিনি তারা আপনারা আপনি আমারও আমাদের তাদের আপনার আপনাদের ওর তার "
    "এমন কোনো কোন সমস্ত আরো আরও খুব অত্যন্ত অনেকটা বেশ একদম একটা একটি দুটো দুইটা কয়েকটা "
    "এই ওই সেই সেইটা সেটা এর মধ্যে পর আগে থেকে দ্বারা পর্যন্ত এবং এন্ড অ্যান্ড হচ্ছে "
    "হিসেবে কাছে বাট মূলত বরং কাজেই যেমনই তেমনই"
).split())
BN_FINAL = BN_VERBS | frozenset(normalize("NFC",
    "না নেই নাই ছিলাম ছিলো করব করবো করি বলুন বলো চাই চান পারি চাইছি দরকার ধন্যবাদ "
    "দিয়েছি গেল দিলাম ভালো ঠিক আছি যাই দেন দিন পেলাম পান পায় পারো "
    "লাগল হলো হল যাব যাবে শুনি পেয়েছি নেব নিব নিবা নেবে নিন দিলেন "
    "থাকে করেন করো করছে বলছি বলবে বলবেন বলল বুঝেছি বুঝলাম "
    "করবে করবেই পাব পাবো পাবে পাবেন যাবো যাবেন হবো বলব বলবো "
    "চলে চলছে চলবে গেলাম নিলাম আসবে এসেছি আসি চায় চেয়েছি থাকব থাকবো"
).split())
BN_CONDITIONS = frozenset("যদি যখন যেহেতু যতক্ষণ যতদিন".split())
BN_SUBJECTS = frozenset("আমরা তুমি তোমরা তিনি তারা আপনারা আপনি".split())
BN_CLAUSE_END = frozenset("তাহলে তাহলেই তবে তাই তখন ততক্ষণ সুতরাং এজন্য".split())
BN_IF_VERBS = frozenset(normalize("NFC",
    "হলে করলে দিলে নিলে থাকলে চাইলে বললে গেলে এলে পেলে পারলে দেখলে জানলে"
).split())
BN_LINKS = frozenset("যে যেটা যিনি যারা যেটি যাকে যার যাদের যেসব যেভাবে".split())
BN_LOCATIVE = frozenset(normalize("NFC", "বিভিন্ন প্রত্যেক প্রতিটি প্রত্যেকটি সমস্ত নানা কয়েক কয়েকটি").split())
BN_ACK = frozenset(normalize("NFC", p) for p in (
    "হ্যাঁ", "না", "হ্যাঁ ঠিক", "ঠিক আছে", "ধন্যবাদ", "অনেক ধন্যবাদ", "বুঝেছি", "হয়ে গেছে"))


def bengali_predicate(word):
    return word in BN_FINAL or word.endswith(("ছেন", "বেন", "লেন", "লাম", "ছি", "ছেনা", "েছে", "চ্ছি"))


def bengali_open_noun(prefix, last):
    # Marked objects, relative clauses and place phrases often precede a
    # predicate. Keep direct questions such as "এখন কয়টা" eligible to close.
    if last.endswith("কে") and len(last) > 3 and last not in {"থাকে", "ডাকে"}:
        return True
    if BN_LINKS.intersection(prefix[-2:]) or last.endswith("গুলোর"):
        return True
    if last.endswith(("টা", "গুলো", "গুলি")) and len(last) > 3:
        return not last.startswith(("কয়", "কত", "কোন")) and not BN_QUESTIONS.intersection(prefix)
    return bool(BN_LOCATIVE.intersection(prefix[-2:]) and last.endswith(("ে", "য়")))


def bengali_cue(words, score, gap, wait, extra):
    """Combine grammatical position with the audio score for Bengali drafts."""
    last = words[-1]
    if not last or not all("\u0980" <= c <= "\u09ff" for c in last):
        return None
    if (len(words) <= 2 and score is not None and score >= .93
            and wait in (1000, 1240) and " ".join(words) in BN_ACK):
        return BN_QUICK_MS, "bn_complete"
    if len(words) < 2 or not any("\u0980" <= w[0] <= "\u09ff" for w in words[-4:-1]):
        return None
    prefix = words[-12:-1]
    # In nested clauses a "then" before the last "if" cannot close that "if".
    marker = next((w for w in reversed(prefix) if w in BN_CONDITIONS or w in BN_CLAUSE_END), None)
    conditional = marker in BN_CONDITIONS
    finite = bengali_predicate(last)
    # A subject can follow its verb in spoken Bengali. Bare subjects and
    # pronouns after a conjunction still need the rest of their clause.
    inverted = last in BN_SUBJECTS and bengali_predicate(prefix[-1]) and not conditional
    if (not conditional and last == "হচ্ছে" and BN_QUESTIONS.intersection(prefix[-3:])
            and score is not None and score >= .8 and wait == 1000):
        return BN_QUICK_MS, "bn_complete"
    linked = marker in BN_CLAUSE_END and bool(BN_CONDITIONS.intersection(prefix))
    if (conditional or (last in BN_OPEN and not inverted) or last in BN_IF_VERBS
            or last == "অনেক" or (last == "আবার" and not bengali_predicate(prefix[-1]))
            or last.endswith(("ভাবে", "রকম", "হইলে"))
            or (last in {"দেখো", "দেখ", "দেখুন"} and BN_QUESTIONS.intersection(prefix))
            or (not finite and not inverted and (linked or bengali_open_noun(prefix, last)))
            or (score is not None and score < .12 and last == "করে")):
        return max(wait, 2300 + extra), "bn_continuation"
    if score is None or wait != 1000:
        return None
    if (finite or inverted) and score >= .60 and len(words) >= 3:
        return BN_QUICK_MS, "bn_complete"
    if "ধন্যবাদ" in prefix and last in {"জন্যে", "জন্যেই"} and score >= .35:
        return BN_QUICK_MS, "bn_complete"
    if score >= .92 and len(words) >= 3 and gap < 640:
        return BN_QUICK_MS, "bn_complete"
    if ((not finite and score < .90 and last != words[-2])
            or (score < .60 and (len(words) <= 4 or last not in BN_VERBS))):
        return 2250 + extra, "bn_uncertain"
    return None


CONNECTORS = CONTINUATIONS | DANGLING_OBJECTS | {
    "can", "could", "would", "should", "will", "gonna", "wanna", "into", "about", "until",
    "যেমন", "অথবা", "তারপরে", "তাহলে", "এটা", "তার", "আমি", "আমাকে",
    "फिर", "परंतु", "और", "मैं", "तो", "उसके", "उसका", "जब",
}


def suffix(text, phrases):
    return any((" " + text).endswith(" " + normalize("NFC", p)) for p in phrases)


def clipped_word(word):
    # A consonant-only English fragment can be the first sound of
    # the next word. Exempt common spoken abbreviations and units.
    return (word.isascii() and word.isalpha() and len(word) <= 4
            and not set(word).intersection("aeiouy")
            and word not in {"dr", "mr", "mrs", "ms", "kg", "km", "pm", "tv", "sms", "hr"})


def pace_wpm(words, speech_ms):
    # Very short answers and implausible ASR counts are poor estimates.
    if words >= 3 and speech_ms >= 900:
        wpm = round(words * 60000 / speech_ms)
        if 45 <= wpm <= 300:
            return wpm
    return None


@dataclass
class SpeakingPace:
    wpm: float | None = None
    gap_ms: float = 0

    def learn(self, rate, gaps):
        if rate is not None:
            self.wpm = rate if self.wpm is None else .7 * self.wpm + .3 * rate
        longest = max((g for g in gaps if g >= 350), default=0)
        # A single successful resumption is useful on the very next turn.
        # Fade it when subsequent accepted answers flow without long pauses.
        self.gap_ms = max(.7 * self.gap_ms, min(3000, longest))

    def policy(self, rows, speech_ms, gaps, wait, score, *, field=None, last_burst_ms=None, sound=None):
        words = [w.strip(".,!?।…:;—-\"“”") for row in rows
                 for w in normalize("NFC", row["text"].casefold()).split()]
        words = [w for w in words if w]
        current = pace_wpm(len(words), speech_ms)
        rate = current or self.wpm
        if current and self.wpm:
            rate = .6 * current + .4 * self.wpm
        # Pace may stretch a probable hesitation, never a clear ending.
        slow = max(-140, min(400, (150 - (rate or 150)) * 5))
        gap = max(self.gap_ms, max(gaps, default=0))
        extra = round(slow + min(440, max(0, gap - 400) * .4))
        draft = " ".join(words[-7:])
        # Until a stable speech rate exists, use the duration of this burst.
        # Once known, allow roughly two word intervals for a brief restart.
        word_ms = min(500, max(250, 60000 / (rate or 150)))
        brief = last_burst_ms is not None and last_burst_ms <= 2 * word_ms
        uncertain = score is not None and score < .60
        acknowledgment = len(words) == 1 and words[0] in ACKNOWLEDGMENTS
        held = sound == "hum" or (sound == "vowel" and uncertain and
                                  (not acknowledgment or score < .40))
        label = "standard"
        if field or wait <= COMPLETE_WAIT_MS:
            label = "fixed"
        elif brief and held and (speech_ms <= 1000 or (gaps and uncertain)):
            wait, label = 3400 + extra, "hesitation"
        elif not words:
            label = "fixed"
        elif suffix(draft, THINKING):
            wait, label = 3300 + max(0, extra), "thinking"
        elif (filled_pause(words[-1]) or suffix(draft, ("i mean", "let me", "you know", "মনে হয়", "अच्छा वो"))
              or (len(words) >= 2 and words[-1] == words[-2] and
                  (words[-1] in CONNECTORS or score is None or score < .8) and
                  words[-1] not in {"yes", "no", "hello", "হ্যাঁ", "না", "हाँ", "नहीं"})):
            wait, label = 3400 + extra, "hesitation"
        elif words[-1] in CONNECTORS or suffix(draft, OPEN):
            wait, label = max(wait, 2250 + extra), "unfinished"
        elif len(words) >= 2 and clipped_word(words[-1]):
            wait, label = max(wait, 1750 + extra), "word_fragment"
        elif (len(words) >= 3 and words[-1].endswith(("ছেন", "বেন", "লেন"))
              and BN_QUESTIONS.intersection(words[-9:-1])):
            wait, label = COMPLETE_WAIT_MS, "question"
        elif bn := bengali_cue(words, score, gap, wait, extra):
            wait, label = bn
        elif (len(words) >= 5 and words[-1] in BN_VERBS and score is not None
              and score < .60 and gap < 650 and wait == 1000):
            # Many Bengali clauses finish with a verb that can also connect
            # two clauses. Give a short grace period when the cues disagree.
            wait, label = 1200, "ambiguous_verb"
        elif uncertain:
            wait, label = max(wait, 1750 + extra), "likely_unfinished"
        elif (score is not None and score >= .90 and len(words) >= 3
              and (wait == 1000 or (gaps and wait in (1350, 2000))
                   or (wait <= 1500 and sum(g >= 640 for g in gaps) >= 2))):
            # A repeated pause or an earlier "hold on" should not delay
            # the completed sentence after the caller resumes.
            wait, label = QUICK_END_MS, "likely_complete"
        elif wait == 1000 and (self.gap_ms >= 500 or (slow >= 140 and (self.wpm or len(words) >= 4)) or
                                (gap >= 650 and score is not None)) and (score is None or score < .70):
            wait, label = 1250 + max(0, extra), "pace"
        # A caller who resumed after a long pause may need that much room
        # again. Use this turn's gaps immediately, without training on it
        # before speaker acceptance. A clear ending still closes promptly.
        continuing = label in {"thinking", "hesitation", "unfinished", "word_fragment",
                               "bn_continuation", "likely_unfinished", "bn_uncertain", "pace"}
        if continuing:
            # The ASR can absorb a filler into an adjacent word. A strongly
            # unfinished sound still needs room, even for a fast speaker.
            # A brief restart after a gap is weaker evidence of the same thing.
            if score is not None and score < .12:
                wait = max(wait, 3350 + extra)
            elif (brief and words and words[-1] not in ACKNOWLEDGMENTS and
                  ((uncertain and (gaps or last_burst_ms <= word_ms or len(words) > 1))
                   or (label == "unfinished" and len(words) > 1))):
                wait = max(wait, (3200 if speech_ms < 900 else 2750) + extra)
            elif label == "likely_unfinished" and score < .40 and len(words) >= 3:
                wait = max(wait, 2500 + extra)
        if continuing or label == "ambiguous_verb":
            wait = max(wait, round(gap + 350))
        return dict(wait_ms=min(4000, wait), cue=label, speech_wpm=current,
                    pace_wpm=round(rate) if rate else None,
                    completion_score=round(score, 4) if score is not None else None)
