"""Bounded pause decisions from a single already-decoded SraVaani draft."""

CONTINUATIONS = frozenset({
    "and", "or", "because", "but", "to", "the", "my", "is", "if", "then", "with", "for", "so",
    "a", "an", "at", "from", "of", "your", "our", "either", "between",
    "আর", "এবং", "কিন্তু", "কারণ", "আমার", "মানে", "যদি", "যে", "তারপর", "জন্য",
    "और", "या", "लेकिन", "क्योंकि", "मेरा", "मेरी", "का", "की", "मतलब", "अगर", "भी", "तो", "के",
    "मुझे", "आपका", "आपकी", "मेरे", "अपने", "जैसे", "कि", "अर्थात", "कृपया",
})
HESITATIONS = frozenset({"uh", "um", "erm", "hmm", "ah", "উম", "হুম", "আহ", "उम्म", "हम्म", "अह"})
DANGLING_OBJECTS = frozenset({"এটাকে", "ওটাকে", "একে", "इसको", "उसको", "इनको", "उनको"})
HOLD_FLOOR = ("hold on", "one moment", "one second", "wait a second", "একটু দাঁড়ান", "একটু অপেক্ষা",
              "रुकिए", "रुकिये", "रुकी है", "रुक जाओ", "एक मिनट", "एक सेकंड")
UNFINISHED_PHRASES = ("हो जा", "काम हो", "করতে গে", "হয়ে যা", "going to", "about to", "you know what i",
                      "i would like", "i want", "let me", "i need", "i mean", "can you", "could you",
                      "मैं चाहता", "मैं चाहती", "मेरा मतलब", "एक बार", "सोच रहा", "सोच रही")
COMPLETE_ENDINGS = ("thank you very much", "that's all", "that is all", "thanks goodbye",
                    "बस इतना ही", "बहुत धन्यवाद", "जी धन्यवाद", "बस हो गया")
COMPLETE_WAIT_MS = 800
QUESTION_WORDS = frozenset("क्या किस कौन कहाँ कहां क्यों कैसे कितना कितनी कितने कब किसने कौनसा".split())
QUESTION_ENDS = frozenset("है हैं था थी थे होगा होगी होंगे हुआ हुई बताओ बताइए बताएँ बताएं बताइये चाहिए".split())


def complete_question(words):
    """Require both a question word and a closing predicate in a short clause."""
    tail = words[-9:]
    if tail and tail[-1] in {"फिर", "जी"}:
        tail = tail[:-1]
    return (len(tail) >= 3 and tail[-1] in QUESTION_ENDS and
            any(w in QUESTION_WORDS for w in tail[:-1]))


SHORT_REPLIES = frozenset({"yes", "no", "হ্যাঁ", "না", "हाँ", "हां", "नहीं", "जी"})
STRUCTURED_FIELDS = frozenset({"phone", "whatsapp_number", "address", "patient_name"})

# The gateway can override these per call. Context is an expectation, never
# authority to turn an incomplete transcript into an affirmation.
CONTEXT_MS = {"confirmation": 200, "doctor": 800, "symptoms": 1000, "faq": 450}


def contextual_policy(policy, rows, context, target_ms=None, *, field=None, gaps=()):
    if not context or field in STRUCTURED_FIELDS or field == "caller_name":
        return policy
    words = [w.strip(".,!?।…:;—-\"“”") for row in rows for w in row["text"].casefold().split()]
    words = [w for w in words if w]
    if not words:
        return policy
    target = target_ms or CONTEXT_MS[context]
    cue = policy["cue"]
    if context == "confirmation":
        if len(words) <= 3 and len(set(words)) == 1 and words[0] in SHORT_REPLIES:
            return dict(policy, wait_ms=target, context=context, cue="explicit_reply")
        # "No, I meant next Tuesday ..." needs a normal conversational pause.
        context, target = "faq", CONTEXT_MS["faq"]
    pace = policy["pace_wpm"]
    extra = min(300, max(0, 120 - (pace or 120)) * 5)
    gap = max(gaps, default=0)
    if gap >= 400:
        extra = max(extra, min(400, round(gap + 120 - target)))
    # Fast question targets apply to completed answers. Never shorten the
    # time the caller needs to finish a thought or repeat a natural pause.
    if cue in {"thinking", "unfinished", "word_fragment", "hesitation", "bn_continuation"}:
        wait = max(policy["wait_ms"], target + extra)
    elif context == "doctor" and words[-1] in {"doctor", "dr", "ডাক্তার", "ডাঃ", "डॉक्टर"}:
        wait = max(target, 1200) + extra
    elif context == "doctor" and len(words) <= 4:
        # A surname alone isn't a sentence. Ignore sentence-completion scores.
        wait = target + extra
    elif cue == "bn_uncertain" and (policy.get("completion_score") or 0) >= .80 and gap < 640:
        # A missing Bengali predicate alone is weak evidence of hesitation
        # when the audio sounds complete and the caller hasn't paused before.
        wait = max(target, 1000) + extra
    elif cue in {"likely_unfinished", "bn_uncertain", "ambiguous_verb", "pace"}:
        wait = max(policy["wait_ms"], max(target, 1000) + extra)
    elif context == "faq" and cue not in {"question", "likely_complete", "bn_complete", "fixed"}:
        # Without clear completion evidence keep extra room for a restart.
        wait = max(target, 900 if len(words) < 3 else 650) + extra
        if policy["wait_ms"] > 1000 or policy.get("completion_score") is None:
            wait = max(wait, policy["wait_ms"])
    else:
        wait = target + extra
    if cue == "standard" and gap >= 640 and context != "doctor":
        wait = max(wait, round(gap + 350))
    return dict(policy, context=context, wait_ms=min(4000, wait))


def shared_pause_ms(wait, *, words, speech_ms, trailing_blanks, token_margin, last_burst_ms=None):
    """Use a completed CTC draft and its acoustic tail at the same decision point."""
    if wait != 1000:
        return wait
    # A short resumption with a weak last token can be the start of a
    # continuation. Give that caller time without delaying ordinary replies.
    if (last_burst_ms is not None and last_burst_ms <= 220
            and words <= 4 and speech_ms <= 1650 and token_margin < 3.0):
        return 1540
    # A tiny fragment provides little completion evidence even when the VAD
    # sees a clean gap. Protect hesitation and short opening acknowledgements.
    if words <= 2 and speech_ms <= 1_200:
        if speech_ms <= 950 and trailing_blanks >= 3 and token_margin < 3.2:
            return 1_540
        return 1_240 if words <= 1 or token_margin < 2.0 or trailing_blanks < 2 else 1_000
    # A confident token can still be part of an unfinished sentence.
    return wait


def endpoint_pause_ms(rows, *, field=None, expecting_short=False, internal_pauses_ms=()):
    words = " ".join(row["text"] for row in rows).casefold().split()
    words = [word.strip(".,!?।…:;—-\"“”") for word in words]
    words = [word for word in words if word]
    if expecting_short and field not in STRUCTURED_FIELDS and len(words) == 1 and words[0] in SHORT_REPLIES:
        return 550
    recent = " ".join(words[-5:])
    if len(words) > 1 and words[-1] in {"not", "don't", "cannot", "मत", "নয়তো"}:
        return 1500
    if any(phrase in recent for phrase in HOLD_FLOOR):
        return 2000
    if words and (words[-1] in DANGLING_OBJECTS
                  or len(words) >= 3 and words[-1] == words[-3] and words[-2] in CONTINUATIONS):
        return 2200
    if (field in STRUCTURED_FIELDS or (words and words[-1] in CONTINUATIONS | HESITATIONS)
            or any(recent == phrase or recent.endswith(" " + phrase) for phrase in UNFINISHED_PHRASES)):
        return 1500
    # A repeated opening often marks a restart. Leave room to complete it,
    # including when the first two words were separated by a short VAD gap.
    if 3 <= len(words) <= 7 and words[0] == words[1] and len(words[0]) >= 3:
        return 1350
    if not field and complete_question(words):
        return COMPLETE_WAIT_MS
    if (not field and not any(gap >= 640 for gap in internal_pauses_ms)
            and any(recent == phrase or recent.endswith(" " + phrase) for phrase in COMPLETE_ENDINGS)):
        return COMPLETE_WAIT_MS
    # A caller who has already paused and resumed within the same answer may
    # still hold the floor at the next pause. Keep ordinary replies at 1 s.
    pauses = [gap for gap in internal_pauses_ms if gap >= 640]
    return min(1500, max(1000, round(max(pauses) + 540))) if len(pauses) >= 2 else 1000
