"""Render local model intents against the player's disconnected clinic calendar."""
import re


INTENTS = ("check_availability", "request_clinic", "other")
SCHEMA = {"type":"object", "properties":{
    "intent":{"type":"string", "enum":list(INTENTS)},
    "date_phrase":{"type":"string"}},
    "required":["intent","date_phrase"], "additionalProperties":False}
INSTRUCTION = (
    "Classify the caller's original request in context. Use check_availability for questions about "
    "doctors, appointment availability, a different day or clinic schedules. Use request_clinic if "
    "the caller asks where to contact the clinic. Use other for unrelated requests. "
    "For date_phrase copy a short exact phrase naming days of the month in the latest user message. "
    "Use an empty string if no calendar dates are mentioned. Return only the requested JSON."
)
CALENDAR = {
    "hi":"यहाँ क्लिनिक का शेड्यूल उपलब्ध नहीं है, इसलिए मैं डॉक्टर के उपलब्ध दिन या समय की पुष्टि नहीं कर सकता। सही तारीख के लिए क्लिनिक से संपर्क करें।",
    "bn":"এখানে ক্লিনিকের সময়সূচি নেই, তাই কোন দিন বা কখন ডাক্তার পাওয়া যাবে তা নিশ্চিত করে বলতে পারছি না। সঠিক তারিখ জানতে ক্লিনিকে যোগাযোগ করুন।",
    "en":"I don’t have the clinic’s schedule here, so I can’t confirm a day or time when the doctor is available. Please contact the clinic to check.",
}
CONTACT = {"hi":"आप किस क्लिनिक से संपर्क करना चाहते हैं?", "bn":"আপনি কোন ক্লিনিকের সঙ্গে যোগাযোগ করতে চান?",
           "en":"Which clinic would you like to contact?"}
OTHER = {"hi":"इस स्थानीय टेस्ट में मैं अपॉइंटमेंट से जुड़े सवालों पर मदद कर सकता हूँ।",
         "bn":"এই স্থানীয় পরীক্ষায় আমি অ্যাপয়েন্টমেন্ট সংক্রান্ত প্রশ্নে সাহায্য করতে পারি।",
         "en":"This local test can help with appointment enquiries."}
DAY_WORDS = ("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
             "sixteen seventeen eighteen nineteen twenty").split()
DAY_WORDS += ["twenty " + w for w in DAY_WORDS[:9]] + ["thirty", "thirty one"]


def render(plan, text, lang):
    intent = plan["intent"]
    if intent != "check_availability":
        return (CONTACT if intent == "request_clinic" else OTHER)[lang]
    phrase = plan["date_phrase"].casefold().strip()
    dates = []
    if phrase and len(phrase) <= 100 and phrase in text.casefold():
        pattern = r"(?<!\w)(?:\d{1,2}(?:st|nd|rd|th)?|" + "|".join(reversed(DAY_WORDS)) + r")(?!\w)"
        for token in re.findall(pattern, phrase):
            n = DAY_WORDS.index(token)+1 if token in DAY_WORDS else int(re.match(r"\d+", token)[0])
            if 1 <= n <= 31 and str(n) not in dates:
                dates.append(str(n))
    if not dates:
        return CALENDAR[lang]
    joined = {"hi":" और ", "bn":" ও ", "en":" and "}[lang].join(dates)
    intro = {"hi":f"आपने {joined} तारीख का ज़िक्र किया है।", "bn":f"আপনি {joined} তারিখের কথা বলেছেন।",
             "en":f"You mentioned the following dates: {joined}."}
    return intro[lang] + " " + CALENDAR[lang]
