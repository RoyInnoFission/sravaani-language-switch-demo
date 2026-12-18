"""Common English speech spellings in Bengali and Hindi ASR output.

Use exact normalized matches. Short homophones such as হল and দস are
ambiguous without context and deliberately receive no English override.
"""
from unicodedata import normalize
import re

ENGLISH_SPELLINGS = frozenset(normalize("NFC", word) for word in """
ইমপ্রেস ইম্প্রেস इंप्रेस इम्प्रेस
ডকুমেন্ট डॉक्यूमेंट डॉक्युमेंट ফরম্যাটিং फॉर्मेटिंग ফর্ম্যাটিং फॉर्मैटिंग
স্পোকেন स्पोकन স্পোক स्पोक টিউটোরিয়াল টিউটোরিয়াল টিউটোরল ट्यूटोरियल ट्यूटोरल
ওয়ার্কস্পেস ওয়ার্ক স্পেস वर्कस्पेस वर्क स्पेस ট্যাব ট্যাবস टैब टैब्स
ভিউ व्यू বাটন বাটনস बटन बटन्स স্লাইড स्लाइड স্ক্রিন स्क्रीन
কম্পিউটার कंप्यूटर কিবোর্ড कीबोर्ड মাউস माउस ফাইল फ़ाइल फाइल
সফটওয়্যার सॉफ्टवेयर সফটওয়্যার ডাউনলোড डाउनलोड আপডেট अपडेट
কোল্ড कोल्ड ব্রিজ ब्रीज़ বাট হিউজ ह्यूज গ্রুপ ग्रुप
বাইক बाइक একচুালি অ্যাকচুয়ালি एक्चुअली ট্যুর टूर পার্ক पार्क
জ্যাকেট जैकेट ডাবল डबल টেস্ট टेस्ट রাইডিং राइडिंग লেয়ারিং लेयरिंग
অ্যাপয়েন্টমেন্ট अपॉइंटमेंट ক্লিনিক क्लिनिक রিপোর্ট रिपोर्ट
হসপিটাল हॉस्पिटल পেশেন্ট पेशेंट ডোজ डोज़ ট্যাবলেট टैबलेट
""".split())

# Render conservative whole-word variants. Leave ambiguous homophones, drug
# names, quantities and units exactly as decoded.
_LATIN = {}
for _line in """
impress ইমপ্রেস ইম্প্রেস इंप्रेस इम्प्रेस
document ডকুমেন্ট डॉक्यूमेंट डॉक्युमेंट
formatting ফরম্যাটিং ফর্ম্যাটিং फॉर्मेटिंग फॉर्मैटिंग
spoken স্পোকেন स्पोकन
tutorial টিউটোরিয়াল ट्यूटोरियल ट्यूटोरल
workspace ওয়ার্কস্পেস वर्कस्पेस
tabs ট্যাবস टैब्स
screen স্ক্রিন स्क्रीन
software সফটওয়্যার सॉफ्टवेयर
download ডাউনলোড डाउनलोड
keyboard কিবোর্ড कीबोर्ड
cold কোল্ড कोल्ड
huge হিউজ ह्यूज
group গ্রুপ ग्रुप
bike বাইক बाइक
actually একচুালি অ্যাকচুয়ালি एक्चुअली
""".strip().splitlines():
    _canonical, *_forms = _line.split()
    _LATIN.update((normalize("NFC", form), _canonical) for form in _forms)


def mixed_orthography(text):
    text = re.sub(r"(?<!\S)(?:वर्क स्पेस|ওয়ার্ক স্পেস)(?!\S)", "workspace", text)
    return re.sub(r"\S+", lambda m: _LATIN.get(normalize("NFC", m[0]), m[0]), text)
