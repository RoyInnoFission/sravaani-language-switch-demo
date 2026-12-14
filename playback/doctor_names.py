"""Conservative directory matching with explicit, auditable Bengali ASR variants."""
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata


CONTEXT = re.compile(r"ডাক্তার|ডক্টর|ডাটর|ডটর|ডক্ট")
# Only reviewed full-name variants may change text, with nearby doctor context.
VARIANTS = (
    ("তিনাকী মুখার্জি", "পিনাকী মুখার্জি", "Pinaki Mukherjee"),
    ("শঙ্করপসাদ সাহা", "শঙ্করপ্রসাদ সাহা", "Shankar Prasad Saha"),
    ("শঙ্করপসাদ সহা", "শঙ্করপ্রসাদ সাহা", "Shankar Prasad Saha"),
)


def phrase_pattern(phrase):
    return re.compile(r"(?<![\w\u0980-\u09ff])" + re.escape(phrase).replace(r"\ ", r"\s+") +
                      r"(?P<suffix>ের|র|কে|বাবু|স্যার)?(?![\w\u0980-\u09ff])")


@lru_cache(maxsize=1)
def directory():
    path = Path(__file__).resolve().parents[1] / "assets/doctor-names.json"
    records = json.loads(path.read_text(encoding="utf8"))["doctors"]
    names = {row["name"] for row in records}
    if any(name not in names for _, _, name in VARIANTS):
        raise ValueError("Reviewed doctor variant is missing from the directory")
    patterns = [(row["name"], phrase_pattern(unicodedata.normalize("NFC", alias)))
                for row in records for alias in row["aliases"]]
    # Corrected spellings may use another legitimate rendering of the surname.
    patterns.extend((name, phrase_pattern(corrected)) for _, corrected, name in VARIANTS)
    return patterns


def doctor_text(text):
    """Return text and provenance. Directory matches are lexical, not audio confidence."""
    patterns = directory()
    normalized = unicodedata.normalize("NFC", text)
    corrections = []
    for variant, corrected, name in VARIANTS:
        def replace(match):
            prefix = normalized[:match.start()].split()[-10:]
            context = " ".join(prefix)
            if not CONTEXT.search(context) or re.search(r"(?:^|\s)(?:না|নয়|নন|নেই)(?:\s|$)", context):
                return match.group()
            after = corrected + (match["suffix"] or "")
            corrections.append(dict(before=match.group(), after=after, doctor=name,
                                    method="reviewed_directory_variant"))
            return after
        normalized = phrase_pattern(variant).sub(replace, normalized)
    selected = normalized if corrections else text
    matches = []
    seen = set()
    for name, pattern in patterns:
        for match in pattern.finditer(unicodedata.normalize("NFC", selected)):
            key = (name, match.start(), match.end())
            if key not in seen:
                matches.append(dict(doctor=name, text=match.group(), method="directory_alias"))
                seen.add(key)
    return dict(text=selected, raw_text=text, doctor_matches=matches, name_corrections=corrections)
