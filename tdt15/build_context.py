"""Build plain UTF-8 decoder phrase lists. Run with the original one-phrase-per-line attachment."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EXTRA = {
    "bn": {
        0: ["শুন্য", "জিরো"],
        6: ["ছয়"],
        9: ["নয়"],
        17: ["সতেরো"],
        18: ["আঠেরো"],
        19: ["উনিশ"],
        35: ["পঁয়ত্রিশ"],
        42: ["বিয়াল্লিশ"],
        57: ["সাতান্নো", "সাতান্না", "সাতানন"],
        73: ["তিয়াত্তর"],
        100: ["এক শো", "এক শত"],
    },
    "hi": {
        0: ["जीरो", "ज़ीरो", "शुन्य"],
        5: ["पांच"],
        6: ["छः"],
        15: ["पन्द्रह"],
        57: ["सत्तावन्न", "सतावन"],
        100: ["एक सौ", "सौ"],
    },
    "en": {0: ["zero"], 100: ["one hundred", "a hundred", "hundred"]},
}


def forms(profiles):
    for n in range(101):
        for lang in ("en", "bn", "hi"):
            p = profiles[lang]
            word = p["words"][n]
            yield word
            for field in ("aliases", "reading_aliases"):
                yield from p.get(field, {}).get(str(n), [])
            yield from EXTRA[lang].get(n, [])
            if lang == "en" and 20 < n < 100 and " " in word:
                yield word.replace(" ", "-")
                yield word.replace(" ", "")
            yield str(n).translate(
                str.maketrans(
                    "0123456789",
                    {"en": "0123456789", "hi": "०१२३४५६७८९", "bn": "০১২৩৪৫৬৭৮৯"}[lang],
                )
            )


def build(source):
    profiles = json.loads((ROOT / "number_profiles.json").read_text("utf8"))
    numbers = list(dict.fromkeys(forms(profiles)))
    original = source.read_bytes()
    existing = set(original.decode("utf-8-sig").splitlines())

    def append(data, lines):
        return (
            data.rstrip(b"\r\n")
            + b"\n"
            + ("".join(line + "\n" for line in lines)).encode()
        )

    (ROOT / "numbers-0-100.txt").write_text("\n".join(numbers) + "\n", "utf8")
    (ROOT / "names-and-numbers.txt").write_bytes(
        append(original, [n for n in numbers if n not in existing])
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
