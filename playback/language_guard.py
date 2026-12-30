"""Language evidence and command patterns adapted from Vaani b2b83b0."""
import re
import unicodedata

from playback.switch_evidence import normalized, tokens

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


COOLDOWN = 15.0
MIN_CONFIRM_MS = 240
MIN_TURN_MS = 600
# Positive grammar evidence only. A name, date, loanword, number or unknown
# token cannot vote just because the recognizer chose a particular script.
_CUES = {
    "bn": """আমি আমরা আমার আমাকে আপনি আপনার আমাদের কী কি কখন কোথায় কবে কেন কিভাবে
        কীভাবে কোন কত চাই দেখাতে হবে হয় আসতে আসব যাব যাবো আছে হবে আছেন বসেন বসবেন
        বসবে বলবেন বলুন করতে করি করব করুন পারি পারব পারবেন পাব পাওয়া যাবে দিন চাইছি
        হচ্ছে লাগবে নেব চাইছিলাম দেখাবো দেখাব জানাবেন পাবো থাকবেন দেখেন দেখবেন""",
    "hi": """मैं मुझे मेरा मेरी हम हमें आप आपके आपको आपका आपकी क्या कब कहाँ कहां क्यों
        कैसे कौन कितना कितने चाहिए है हैं हूँ हूं होगा होगी होंगे दिखाना दिखाने चाहता चाहती
        करना करवाना करते करनी करूँ करूं करें कीजिए बताइए बताइये बताएं बताओ आएंगे आएँगे
        बैठते बैठेंगे बैठेंगी मिल मिलेगा मिलेंगे सकता सकती सकते जाना आना चाहिये
        बोलिए बताना रहा रही रहे लगता लगेगा देखना देखेंगे चाहिए मिलना मिलेगी""",
    "en": """i we me my you your where when which who why what how much many do does did
        can could will would should may is are am was were have has want need like to for
        tell show get find see available come visit book looking please know going open
        there any here give check make""",
}
CUES = {lang: set(normalized(words).split()) for lang, words in _CUES.items()}
# Avoid weak pairs like "I am", "my name", "to me" and incidental pronouns.
ANCHORS = {
    "bn": set(normalized("কী কি কখন কোথায় কবে কেন কিভাবে কীভাবে কোন কত চাই দেখাতে হবে আসতে আসব যাব যাবো আছে আছেন বসেন বসবেন বসবে বলবেন বলুন করতে করব করুন পারি পারব পারবেন পাব পাওয়া যাবে চাইছি লাগবে নেব চাইছিলাম দেখাবো দেখাব জানাবেন পাবো থাকবেন দেখেন দেখবেন").split()),
    "hi": set(normalized("क्या कब कहाँ कहां क्यों कैसे कौन कितना कितने चाहिए होगा होगी दिखाना दिखाने चाहता चाहती करना करवाना करें कीजिए बताइए बताइये बताएं बताओ आएंगे आएँगे बैठते बैठेंगे बैठेंगी मिलेगा मिलेंगे सकता सकती सकते जाना आना बोलिए बताना लगेगा देखना देखेंगे मिलना मिलेगी").split()),
    "en": set("where when which who why what how can could will would should want need tell show get find see available come looking know going give check make".split()),
}
# Common West Bengal appointment questions and inflected forms. Names,
# weekday words, numbers and a standalone filler still carry no vote.
_BN_FORMS = normalized("""
    কে কার কাকে কোনটা কোথায় কোথা কতক্ষণ কটায় কটার কয়টা
    বসছে বসছেন বসতে বসতেন বসেননি দেখাচ্ছেন দেখাতে দেখাবেন দেখায়
    আসছেন আসেন আসবে আসবেন আসবো আসলে এলে যাচ্ছেন যাই যেতে গেলে যাবেন
    চাইছে চাইছিল চাইছেন চায় চান লাগছে লাগবে লাগে লাগতে লাগতো
    পাচ্ছি পেতে পাওয়া যাবে পেলে পাবেন পারবো পারছি পারবেন পারেন পারলে
    থাকেন থাকছে থাকবে ছিলেন করছেন করলে করবো করান করাতে করবেন জানাবেন জানান
    বলছেন বলবেন বলুন বলতে বলছি হচ্ছে হন হয়েছিল মিলবে খুলবে খুলছে খোলে
""").split()
CUES["bn"].update(_BN_FORMS)
ANCHORS["bn"].update(_BN_FORMS)

PROMPTS = {
    "bn": {"en": "আপনি কি চান আমি ইংরেজিতে কথা বলি?", "hi": "আপনি কি চান আমি হিন্দিতে কথা বলি?"},
    "hi": {"en": "क्या मैं अंग्रेज़ी में बात करूँ?", "bn": "क्या मैं बांग्ला में बात करूँ?"},
    "en": {"bn": "Would you like me to continue in Bengali?", "hi": "Would you like me to continue in Hindi?"},
}

ACCEPT = {normalize(w) for w in (
    "yes", "yeah", "yes please", "yes please switch", "yes yes", "yes go ahead",
    "হ্যাঁ", "হ্যা", "হাঁ", "জি হ্যাঁ", "হ্যাঁ বলুন", "হ্যাঁ হ্যাঁ", "ইয়েস",
    "हाँ", "हां", "जी हाँ", "हाँ जी", "हां जी", "हाँ हाँ", "हाँ बोलिए", "येस",
)}
DECLINE = {normalize(w) for w in (
    "no", "no thanks", "no please", "no no", "no keep it", "না", "না না",
    "না থাক", "না লাগবে না", "না প্লিজ", "नहीं", "नही", "नहीं जी", "नहीं नहीं",
)}

CONFIRM_AGAIN = {
    "bn": {"hi": "স্পষ্ট শুনতে পাইনি। বদলাতে চাইলে বলুন, হিন্দিতে কথা বলুন। নইলে বলুন, না।",
           "en": "স্পষ্ট শুনতে পাইনি। বদলাতে চাইলে বলুন, ইংরেজিতে কথা বলুন। নইলে বলুন, না।"},
    "hi": {"bn": "साफ़ नहीं सुनाई दिया। बदलने के लिए कहें, बंगाली में बोलिए। वरना नहीं कहें।",
           "en": "साफ़ नहीं सुनाई दिया। बदलने के लिए कहें, अंग्रेजी में बोलिए। वरना नहीं कहें।"},
    "en": {"bn": "I couldn't hear clearly. Say “Speak in Bengali” to switch, or say no.",
           "hi": "I couldn't hear clearly. Say “Speak in Hindi” to switch, or say no."},
}

# Only match a full request clause. Keep independent appointment clauses.
LANGUAGES = {normalize(name): lang for lang, names in NAMES.items() for name in names}
LANGUAGES.update({"বাংলাতে": "bn", "इंग्लिश": "en", "बांगला": "bn"})
_NAME = "(?P<name>" + "|".join(map(re.escape, LANGUAGES)) + ")"
_REQUESTS = tuple(re.compile(pattern.replace("@", _NAME)) for pattern in (
    r"(?:প্লিজ |ক্যান ইউ |কুড ইউ )?(?:সুইচ|চেঞ্জ) টু @(?: প্লিজ)?",
    r"(?:प्लीज |प्लीज़ |कैन यू |कुड यू )?(?:स्विच|चेंज) (?:टू|टु) @(?: प्लीज)?",
    r"(?:আমি |আমরা |আপনি |দয়া করে |প্লিজ |আমার সাথে |আমার সঙ্গে |এখন থেকে |কি ){0,4}@(?:তে|য়|য়)?(?: ভাষায়)? (?:কথা |ভাষায় )?(?:বলতে চাইছি|বলতে চাইবো|বলতে চাই|বলব|বলবো|বলুন তো|বলুন প্লিজ|বলবেন প্লিজ|বলতে হবে|কথা বলুন|বলুন|বলবা|বলো|বল|বলবেন|বলতে পারি|বলতে পারেন|বলতে পারবেন|সুইচ করুন|সুইচ করতে চাই|চেঞ্জ করুন|চেঞ্জ করতে চাই|বদলে দিন|উত্তর দিন)",
    r"(?:আমি |আপনি |প্লিজ )?(?:ভাষা|ভাষাটা|ল্যাঙ্গুয়েজ) @(?:তে|য়|য়)? (?:করুন|করে দিন|বদলে দিন|চেঞ্জ করুন|বদলান)",
    r"(?:please )?(?:i want to |i would like to |can you |could you |can we )?(?:switch|change|go back)(?: the language)? to @(?: please)?",
    r"(?:मुझे |कृपया |आप )?@ में (?:बात करो|बात करिए|बात कीजिए|बात करना चाहता हूँ|बात करनी है|बोलो|बोलिए|बोलिये|बोलना है|बोलें|बात करें|जवाब दीजिए)",
    r"(?:मैं|हम) @ में (?:बात करना|बोलना|बात करनी) (?:चाहूँगा|चाहूंगा|चाहूँगी|चाहूंगी|चाहेंगे|चाहेंगी)",
    r"(?:मैं |मुझे |हम )?@ में (?:बात कीजिएगा|बात कीजियेगा|बात करूँगा|बात करूंगा|बात करूँगी|बात करूंगी|बोलियेगा|बोलिएगा)",
    r"(?:আমি |আপনি |একটু |আমার সঙ্গে |আমার সাথে ){0,3}@(?:তে|য়|য়)? (?:কথা )?(?:বলুম|বলবেন কি|বলতে চাইছি|বলতে চাইবো|বলতে চাইব|বলতে চাইছিলাম|বলুন না|বলবেন তো)",
    # The mixed decoder can render a spoken English request in the
    # current script. Require the whole command, never a borrowed word.
    r"(?:(?:आई|आइ) (?:वुड|वड|वूड) (?:लाइक|लायक) (?:टू|टु|तो) |(?:कैन|कुड) यू |प्लीज |प्लीज़ )?(?:स्पीक|टॉक|कंटिन्यू) (?:इन )?@(?: प्लीज)?",
    r"(?:আই (?:উড|উড্|উড়) লাইক (?:টু|টূ) |(?:ক্যান|কুড) ইউ |প্লিজ )?(?:স্পিক|টক|কন্টিনিউ) (?:ইন )?@(?: প্লিজ)?",
    r"(?:please )?(?:i (?:want|would like|need|prefer) to|i[' ]?d like to|can we|could we|let s|can you|could you|would you) (?:please )?(?:speak|talk|continue|respond|reply|answer)(?: to me| with me)? (?:in )?@(?: please)?",
    r"(?:please )?(?:speak|talk|continue|reply|respond|answer)(?: to me| with me)? (?:in )?@(?: please)?",
    r"(?:मुझे|मुझको|हमें|मेरे को) @ में (?:बात (?:करना|करनी)|बोलना|बोलनी|जवाब चाहिए)(?: है)?",
    r"(?:मैं|हम) @ में (?:बात करना|बोलना) (?:चाहता|चाहती|चाहते) (?:हूँ|हूं|हैं)",
    r"(?:क्या )?(?:आप |हम )?(?:कृपया |प्लीज )?@ में (?:बात (?:करिए|करिये|कीजिये|कीजिए|करें|करोगे|करेंगे|करेंगी)|बोलिए|बोलिये|(?:बात कर|बोल) सक(?:ते|ती) हैं)",
    r"(?:আমি |আমরা |আমার সাথে |আমার সঙ্গে |আপনি |দয়া করে |প্লিজ |কি ){0,4}@(?:তে|য়|য়)? (?:কথা বলতে চাই|বলতে চাই|কথা বলবেন|কথা বলুন|কথা বলো|কথা বলি|বলুন|বলবেন|উত্তর দিন|কথা বলতে পারবেন|বলতে পারবেন|কথা বলা যাবে)",
))


_FILLERS = set(normalize("বা আচ্ছা হ্যাঁ জি হ্যালো হ্যাঁজি हाँ हां जी अच्छा yes hello").split())


def _command(norm):
    if not norm or norm in LANGUAGES:
        return None
    for rule in _REQUESTS:
        match = rule.fullmatch(norm)
        if match:
            return LANGUAGES[match["name"]]
    return choice(norm)


def _clause_target(clause):
    words = normalize(clause).split()
    while words and words[0] in _FILLERS:
        words.pop(0)
    norm = " ".join(words)
    if not any(name in norm for name in LANGUAGES):
        return None
    target = _command(norm)
    if target:
        return target
    # ASR frequently merges two requests without a punctuation boundary.
    # Both parts must request the same language, with no unrelated words.
    if len(words) <= 24 and sum(w in LANGUAGES for w in words) >= 2:
        for i in range(1, len(words)):
            a, b = " ".join(words[:i]), " ".join(words[i:])
            left, right = _command(a), _command(b)
            if (left or right) and (left or LANGUAGES.get(a)) == (right or LANGUAGES.get(b)):
                return left or right
    return None


def directive(text):
    clauses = [c.strip() for c in re.split(r"[।.!?,;\n]+", text) if c.strip()]
    targets = set()
    remainder = []
    for clause in clauses:
        target = _clause_target(clause) or choice(clause)
        if target:
            targets.add(target)
        elif normalize(clause) not in _FILLERS:
            remainder.append(clause)
    if any(normalize(part) in {"no", "not", "না", "नहीं"} for part in remainder):
        return None, text
    if len(targets) != 1:
        return None, text
    return targets.pop(), " ".join(remainder)


def grammar(text):
    votes = {lang: set() for lang in CUES}
    for word, lang in tokens(text):
        word = normalized(word)
        if lang in votes and word in CUES[lang]:
            votes[lang].add(word)
    total = sum(map(len, votes.values()))
    for lang, evidence in votes.items():
        if len(evidence) >= 2 and evidence & ANCHORS[lang] and 100 * len(evidence) > 95 * total:
            return lang
    return None



def retry_command(text, pcm, decode):
    """One local pass over at most six seconds. Preserve the source transcript."""
    if not 0 < len(pcm) <= 96000:
        return None
    text = normalize(text)
    if (not re.fullmatch(r"(?:i would|i want|i d|please|can you|could you) .{1,80}", text)
            or not re.search(r"(?:speak|স্পিক|স্পীক|स्पीक|switch)", text)
            or not re.search(r"[\u0900-\u09ff]", text)
            or re.search(r"\b(?:not|never|doctor|patient|appointment|no|don)\b|না|नहीं|डॉक्टर|ডাক্তার", text)
            or directive(text)[0]):
        return None
    import numpy as np
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 300)
    if active.size:
        try:
            alternate = decode(np.pad(pcm[active[0]:active[-1]+1], 960))
        except (RuntimeError, ValueError, OSError):
            return None
        if isinstance(alternate, str) and normalize(alternate) not in LANGUAGES:
            target, rest = directive(alternate)
            if target and not rest:
                return target
    return None
