"""Per-conversation reply preference, independent of ASR stream lifetimes."""
import time

from playback.language_guard import (
    ACCEPT, DECLINE, COOLDOWN, MIN_TURN_MS, MIN_CONFIRM_MS, PROMPTS, CONFIRM_AGAIN,
    directive as instruction, grammar, normalize,
)

QUESTIONS = {
    "bn": "আপনি কোন ভাষায় উত্তর শুনতে চান—বাংলা, হিন্দি, নাকি ইংরেজি?",
    "hi": "आप किस भाषा में जवाब चाहेंगे—बंगाली, हिन्दी या अंग्रेज़ी?",
    "en": "Which language would you like me to answer in: Bengali, Hindi, or English?",
}
class ReplyPreference:
    def __init__(self):
        self.previous_cue = None
        self.offer = None
        self.until = 0
        self.preferred = None
        self.pending = None
        self.established = False
        self.detected_language = None
        self.last_reply_language = None

    def language_mix(self, evidence, reply_language):
        """Project the source request's ASR evidence once, after any clarification."""
        from tdt15.pace import speed_fields
        from playback.interruption import signal_fields
        previous = self.detected_language
        if evidence["decisive"]:
            self.detected_language = evidence["language"]
        prior_reply = self.last_reply_language
        self.last_reply_language = reply_language
        return {
            "reply_language": reply_language,
            "total_words": evidence["words"],
            **speed_fields(evidence),
            **signal_fields(evidence),
            "word_counts": evidence["counts"],
            "word_percent": evidence["percent"],
            **{k: evidence[k] for k in ("leader", "score_pct", "threshold_pct", "decisive", "switch_reason")},
            "previous_language": previous,
            "detected_language": self.detected_language,
            "language_changed": previous is not None and previous != self.detected_language,
            "previous_reply_language": prior_reply,
            "reply_language_changed": prior_reply is not None and prior_reply != reply_language,
            "preferred_reply_language": self.preferred,
        }

    def accept(self, text, route, current, *, verified=False, guarded=False, recovered=None):
        """Return (action, content, reply language, source turn evidence)."""
        now = time.monotonic()
        previous, self.previous_cue = self.previous_cue, None
        selected, remainder = instruction(text)
        if not selected and recovered in QUESTIONS:
            selected, remainder = recovered, ""
        duration = route.get("voice_activity_ms") or route.get("speech_ms") or 0
        if self.offer:
            target, original, evidence, retried = self.offer
            self.offer = None
            response = normalize(text)
            if not selected and verified and response in ACCEPT and duration >= MIN_CONFIRM_MS:
                selected, remainder = target, ""
            elif not selected:
                if (not retried and verified and MIN_CONFIRM_MS <= duration <= 1000
                        and response not in DECLINE and len(response.split()) <= 3
                        and not grammar(text)):
                    self.offer = (target, original, evidence, True)
                    return "ask", CONFIRM_AGAIN[current][target], current, evidence
                self.until = now + COOLDOWN
                if response not in ACCEPT | DECLINE and (grammar(text) or len(response.split()) > 3):
                    original += "\n" + text
                return "answer", original, current, evidence
            self.pending = (original, evidence)
        # The isolated name Hindi can lose its nasal in microphone ASR.
        # Accept these spellings only as a direct reply to the three-way choice.
        if self.pending and not selected and normalize(text) in {"हेदी", "हिदी", "हिन्दि", "হিদি", "হিনদি"}:
            selected, remainder = "hi", ""
        if selected:
            self.until = now + COOLDOWN
            self.preferred = selected
            self.established = True
        if self.pending:
            original, evidence = self.pending
            if not selected and normalize(text) not in ("any language", "either", "continue", "कोई भी", "যেকোনো ভাষা"):
                if len(text.split()) > 3:
                    self.pending = (original + "\n" + text, evidence)
                messages = {"bn":"আপনার অনুরোধটি রাখা আছে। ভাষার নামটি বলতে পারেন।",
                            "hi":"आपका अनुरोध मेरे पास है। आप भाषा का नाम बता सकते हैं।",
                            "en":"I still have your request. You can say the language name."}
                return "waiting", messages[current], current, evidence
            self.pending = None
            self.established = True
            if selected and remainder:
                original += "\n" + remainder
            return "answer", original, self.preferred or current, evidence
        if selected:
            if remainder:
                return "answer", remainder, selected, route
            return "confirm", {"hi": "ठीक है, मैं हिन्दी में जवाब दूँगा।", "bn": "ঠিক আছে, আমি বাংলায় উত্তর দেব।",
                               "en": "I'll answer in English."}[selected], selected, route
        if guarded and self.established:
            # A verified turn can accumulate evidence during cooldown. Only
            # a fresh qualifying turn after expiry may emit a question.
            target = grammar(text) if verified and duration >= MIN_TURN_MS else None
            if target and target != current and route.get("switch_reason") not in (
                    "audio_conflict", "phonetic_conflict", "neutral", "insufficient_words"):
                if previous == target and now >= self.until:
                    self.offer = (target, text, route.copy(), False)
                    return "ask", PROMPTS[current][target], current, route
                self.previous_cue = target
            return "answer", text, current, route
        if self.preferred:
            return "answer", text, self.preferred, route
        if not route or route.get("switch_reason") in ("neutral", "insufficient_words", "phonetic_conflict", "audio_conflict"):
            return "answer", text, current, route
        language = route.get("language") or current
        if route.get("words") == 1:
            language = current
        elif route.get("decisive") is False:
            mixed = sum(route.get("counts", {}).get(k, 0) > 0 for k in QUESTIONS) >= 2
            if mixed and not self.established:
                language = route.get("acoustic_language") or route.get("leader") or language
                self.pending = (text, route.copy())
                return "ask", QUESTIONS[language], language, route
            language = current if self.established else route.get("acoustic_language") or language
        self.established |= route.get("words") != 1
        return "answer", text, language, route

    def annotate(self, turn):
        """Add a call-scoped reply decision without changing acoustic language."""
        speaker = turn.get("speaker") or {}
        if not all(speaker.get(k) for k in ("accepted", "voice_match", "reference_ready")):
            self.previous_cue = None
            return
        name = turn.get("bengali_name") or {}
        if name.get("clarify") and not self.pending and not self.offer:
            self.previous_cue = None
            turn["reply_decision"] = dict(action="clarify", language="bn", content=name["clarify"])
            return
        current = self.last_reply_language or "en"
        action, content, lang, _ = self.accept(
            turn["transcript"], turn.copy(), current, guarded=True, verified=True,
            recovered=turn.get("recovered_command"))
        self.last_reply_language = lang
        turn["reply_decision"] = dict(action=action, language=lang, content=content)
