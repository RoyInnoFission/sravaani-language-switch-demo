"""Speech timing for the 16 kHz TDT stream, independent of endpoint hangover."""

from dataclasses import dataclass


def speed_fields(turn):
    """Only accept numeric ASR fields, including an explicitly unavailable rate."""
    if not turn or "voice_activity_ms" not in turn:
        return {}
    keys = (
        "word_count",
        "voice_activity_ms",
        "total_duration_ms",
        "silence_ms",
        "speech_wpm",
        "average_speech_wpm",
    )
    return {
        k: turn[k]
        for k in keys
        if k in turn and (turn[k] is None or type(turn[k]) is int and turn[k] >= 0)
    }


def active_samples(regions, end):
    total = 0
    for region in regions:
        left = region["start"]
        right = min(end, region["end"])
        if right <= left:
            continue
        total += right - left
        for a, b in region.get("inactive", ()):
            total -= max(0, min(right, b) - max(left, a))
    return total


@dataclass
class PaceTotals:
    words: int = 0
    active_ms: int = 0

    def add(self, turn):
        duration = turn["voice_activity_ms"]
        words = turn["word_count"]
        if duration and words:
            self.words += words
            self.active_ms += duration
        turn["average_speech_wpm"] = (
            round(self.words * 60000 / self.active_ms) if self.active_ms else None
        )


def metrics(text, samples, total_samples):
    # Compute speed from samples, rounding only once at the output boundary.
    words = len(text.split())
    active_ms = round(samples / 16)
    total_ms = round(total_samples / 16)
    rate = round(words * 960000 / samples) if words and samples else None
    return dict(
        word_count=words,
        speech_ms=active_ms,
        voice_activity_ms=active_ms,
        total_duration_ms=total_ms,
        silence_ms=total_ms - active_ms,
        speech_wpm=rate,
        average_speech_wpm=rate,
    )
