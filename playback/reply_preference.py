"""Per-conversation reply preference, independent of ASR stream lifetimes."""
import re
import unicodedata

QUESTIONS = {
    "bn": "আপনি কোন ভাষায় উত্তর শুনতে চান—বাংলা, হিন্দি, নাকি ইংরেজি?",
    "hi": "आप किस भाषा में जवाब चाहेंगे—बंगाली, हिन्दी या अंग्रेज़ी?",
    "en": "Which language would you like me to answer in: Bengali, Hindi, or English?",
}
NAMES = {
    "bn": ("bengali", "bangla", "বাংলা", "বাংলায়", "बंगाली", "बांग्ला"),
    "hi": ("hindi", "हिंदी", "हिन्दी", "हिंदि", "হিন্দি", "হিন্দী", "হিন্দিতে"),
    "en": ("english", "ইংরেজি", "ইংরেজিতে", "ইংলিশ", "इंग्लिश", "अंग्रेज़ी", "अंग्रेजी"),
}


def normalize(text):
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in unicodedata.normalize("NFC", text).casefold()).split())


def choice(text):
    text = normalize(text)
    for lang, names in NAMES.items():
        for name in names:
            term = re.escape(normalize(name))
            if re.fullmatch(r"(?:please |in )?" + term +
                            r"(?: please| में| में बोलिए| में जवाब दीजिए| में जवाब दें| में बात करें| তে| বলুন| কথা বলুন| ভাষায় বলুন)?", text):
                return lang
            if re.fullmatch(r"(?:(?:can|could) you )?(?:please )?"
                            r"(?:(?:answer|reply|respond|speak)(?: to me)? (?:in )?|switch to )"
                            + term + r"(?: please)?", text):
                return lang
    return None


def instruction(text):
    """Match an explicit reply directive in a clause; preserve a substantive request."""
    direct = choice(text)
    if direct:
        return direct, ""
    clauses = [s.strip() for s in re.split(r"[।.!?,;\n]+", text) if s.strip()]
    matches = [(i, choice(s)) for i, s in enumerate(clauses) if choice(s)]
    if len(matches) == 1:
        i, lang = matches[0]
        return lang, " ".join(s for j, s in enumerate(clauses) if i != j)
    return None, text


class ReplyPreference:
    def __init__(self):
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

    def accept(self, text, route, current):
        """Return (action, content, reply language, source turn evidence)."""
        selected, remainder = instruction(text)
        # The isolated name Hindi can lose its nasal in microphone ASR.
        # Accept these spellings only as a direct reply to the three-way choice.
        if self.pending and not selected and normalize(text) in {"हेदी", "हिदी", "हिन्दि", "হিদি", "হিনদি"}:
            selected, remainder = "hi", ""
        if selected:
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
