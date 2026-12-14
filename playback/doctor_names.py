"""Reference-only doctor matching for reviewing saved ASR outputs."""
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata


CONTEXT = re.compile(r"ডাক্তার|ডক্টর|ডাটর|ডটর|ডক্ট")


def phrase_pattern(phrase):
    return re.compile(r"(?<![\w\u0980-\u09ff])" + re.escape(phrase).replace(r"\ ", r"\s+") +
                      r"(?P<suffix>ের|র|কে|বাবু|স্যার)?(?![\w\u0980-\u09ff])")


@lru_cache(maxsize=1)
def directory():
    path = Path(__file__).resolve().parents[1] / "assets/doctor-names.json"
    records = json.loads(path.read_text(encoding="utf8"))["doctors"]
    patterns = [(row["name"], phrase_pattern(unicodedata.normalize("NFC", alias)))
                for row in records for alias in row["aliases"]]
    return patterns


def doctor_text(text):
    """Compare the supplied text with aliases, preserving its exact characters."""
    patterns = directory()
    normalized = unicodedata.normalize("NFC", text)
    matches = []
    seen = set()
    for name, pattern in patterns:
        for match in pattern.finditer(normalized):
            key = (name, match.start(), match.end())
            if key not in seen:
                matches.append(dict(doctor=name, text=match.group(), method="reference_alias",
                                    status="Unverified reference match"))
                seen.add(key)
    return dict(text=text, raw_text=text, doctor_matches=matches, name_corrections=[])
