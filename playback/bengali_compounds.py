"""Compare two observed Bengali names, never generate a patient identity.

Only forward joins are attempted. A joined form must already occur in the
other reading. The last word is reserved as an independent surname anchor.
"""
import re
from unicodedata import normalize

# Productive second elements, not a roster of patients. Avoid treating every
# arbitrary space (including given name / family name) as removable.
_HEADS = frozenset(normalize("NFC", """
দীপ দ্বীপ জ্যোতি নাথ চন্দ্র কান্ত কান্তি মণি মনি মোহন রঞ্জন রঞ্জনা
কুমার কুমারী কিশোর কিশোরী লাল সুন্দর সুন্দরী জীবন ময় ময়ী
দেব দেবী নারায়ণ গোপাল প্রসাদ প্রকাশ প্রিয়া প্রিয় প্রতাপ রাজ রূপ
শঙ্কর শংকর কৃষ্ণ কমল পদ্ম লতা মালা মিতা শ্রী ব্রত বালা বরণ
ভূষণ শেখর ভানু রতন রত্ন ধর্ম ধন জিত জিৎ জয় জয়া নন্দ নন্দন
চরণ রাম গঙ্গা বিন্দু হরি চৈতন্য সাগর সেনা বীর রঞ্জিত বর্ধন
আনন্দ আনন্দী আদিত্য আশিস আশীষ ইন্দ্র ঈশ ঈশ্বর উদয় ঋষি
অরুণ অংশু অঙ্কুর অঞ্জন অঞ্জনা অমৃত অভা আভা আলোক আশা
কিরণ কুসুম কেতন কল্প কল্পনা কার্তিক কীর্তি কণা কৌশিক
গৌর গৌরী গীতা গীত গতি গোপী গুণ গুরু গোবিন্দ গৌতম
চন্দন চন্দনা চন্দ্রা চূড়া চিত্রা চিন্ময় চেতনা জ্যোতিষ জ্যোৎস্না
তনু তম তমা তরু তারা তীর্থ তেজ তোষ তৃষা দয়াল
দীপা দীপ্ত দীপ্তি দীপন দীপিকা দ্যুতি দেবতা দেবেশ ধারা ধ্বনি
নয়ন নয়না নন্দা নন্দিনী নীল নিশা নীলা নিকেতন নির্মল নিবাস
পতি প্রীত প্রীতি প্রেম প্রাণ প্রভা প্রভাত প্রতিম প্রতিমা প্রতীক
পর্ণা পল্লব পল্লবী পূর্ণ পূর্ণা পুষ্প পুষ্পা বন্ধু বর বাণী বিকাশ বিক্রম
ব্রতী বিমল বিজয় বিনয় বিহারী বিন্দু বীণা বিভা ভারতী
ভদ্র ভদ্রা ভব ভূতি মঙ্গল মাধব মাধবী ময়ুখ ময়ূর মিলন
মাল্য মিলা মুখী ময়ূরী মঞ্জরী মঞ্জু মৌলি মালিনী মিতা মুদ্রা
রঞ্জিনী রত্না রক্ষা রবি রমা রূপা রেখা রাগ রাগিণী রুদ্র লক্ষ্মী লীনা
শুভ শুভ্র শ্রী শিখা শক্তি শান্ত শান্তি শীল শোভা শোভন শরণ শরৎ
সঙ্গীতা সাথী সুধা সুন্দরি সুমন সীমা স্মিতা স্নেহ স্বরূপ হাসি হিত
""").split())
# Vowel signs corresponding to independent initials.
_SIGNS = dict(zip("অআইঈউঊঋএঐওঔ", ("", "া", "ি", "ী", "ু", "ূ", "ৃ", "ে", "ৈ", "ো", "ৌ"), strict=True))
_GUNA = dict(zip("অআইঈউঊঋএঐওঔ", ("া", "া", "ে", "ে", "ো", "ো", "র্", "ৈ", "ৈ", "ৌ", "ৌ"), strict=True))
_VOICED = "গঘঙজঝঞডঢণদধনবভমযরলহ"


def joins(left, right):
    """Candidate surface forms for one internal boundary, for comparison only."""
    if not left or not right:
        return
    first, rest = right[0], right[1:]
    if right in _HEADS:
        yield left + right
    if first in _SIGNS:
        if left.endswith("া") or "ক" <= left[-1] <= "হ":
            yield left.removesuffix("া") + _GUNA[first] + rest
        elif left[-1] in "িীুূ":
            front = left[-1] in "িী"
            if first in ("ইঈ" if front else "উঊ"):
                yield left[:-1] + ("ী" if front else "ূ") + rest
            else:
                yield left[:-1] + ("্য" if front else "্ব") + _SIGNS[first] + rest
        elif left.endswith("ৃ"):
            yield left[:-1] + "্র" + _SIGNS[first] + rest
    # A homorganic nasal can be written as a conjunct or anusvara.
    if left.endswith("ম্"):
        for initials, nasal in (("কখগঘ", "ঙ"), ("চছজঝ", "ঞ"), ("টঠডঢ", "ণ"),
                                ("তথদধ", "ন"), ("পফবভ", "ম")):
            if first in initials:
                yield left[:-2] + nasal + "্" + right
                yield left[:-2] + "ং" + right
                break
        if first in "যরলশষসহ":
            yield left[:-2] + "ং" + right
    # Consonant voicing and assimilation, including Bengali khanda ta.
    base = left.removesuffix("ৎ") if left.endswith("ৎ") else left.removesuffix("ত্")
    if base != left:
        if first in _SIGNS:
            yield base + "দ" + _SIGNS[first] + rest
        elif first in "চছজঝল":
            yield base + {"চ":"চ", "ছ":"চ", "জ":"জ", "ঝ":"জ", "ল":"ল"}[first] + "্" + right
        elif first in "শহ":
            yield base + ("চ্ছ" if first == "শ" else "দ্ধ") + rest
        elif first in "নম":
            yield base + "ন্" + right
        elif first in _VOICED:
            yield base + "দ্" + right
    if left.endswith(("ক্", "চ্", "ট্", "প্")) and (first in _SIGNS or first in _VOICED):
        final = {"ক":"গ", "চ":"জ", "ট":"ড", "প":"ব"}[left[-2]]
        yield left[:-2] + final + (_SIGNS[first] + rest if first in _SIGNS else "্" + right)
    # Visarga. A pronounced o before voiced consonants, or r after i/u.
    if left.endswith("ঃ") and len(left) > 1:
        stem = left[:-1]
        if stem[-1] in "িীুূ":
            if first in "কখপফ":
                yield stem + "ষ্" + right
            if first in _VOICED:
                yield stem + "র্" + right
            elif first in _SIGNS:
                yield stem + "র" + _SIGNS[first] + rest
        elif "ক" <= stem[-1] <= "হ" and first in _VOICED:
            yield stem + "ো" + right
        if first in "চছটঠতথ":
            yield stem + ("শ" if first in "চছ" else "ষ" if first in "টঠ" else "স") + "্" + right


def _forms(parts):
    # At most three given-name components. Evaluate both associations.
    if len(parts) == 1:
        return {parts[0]}
    return {word for i in range(1, len(parts))
            for left in _forms(parts[:i]) for right in _forms(parts[i:])
            for word in joins(left, right)}


def same_compound(one, two):
    """A single witnessed spacing or sandhi variation with an unchanged surname."""
    a, b = (normalize("NFC", x).replace("-", " ").split() for x in (one, two))
    if not (2 <= len(a) <= 4 and 2 <= len(b) <= 4 and a[-1] == b[-1]):
        return False
    if any(not re.fullmatch(r"[অ-হ][ঀ-ৣ]{0,59}", w) for w in a + b):
        return False
    if a == b:
        return True
    if len(a) > len(b):
        a, b = b, a
    if len(a) == len(b):
        return False
    # Match one joined token against two or three successive literal tokens.
    width = 1 + len(b) - len(a)
    return any(a[:i] == b[:i] and a[i+1:] == b[i+width:]
               and a[i] in _forms(tuple(b[i:i+width])) for i in range(len(a)-1))
