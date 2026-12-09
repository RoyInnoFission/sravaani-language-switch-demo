"""Refine brief, pause-bounded language changes during file replay."""
from itertools import groupby

from detector import HOP, LANGUAGES, RATE, WINDOW


def speech_groups(regions):
    """Group speech across short hesitations, keeping pauses of 700 ms or more."""
    groups = []
    for region in regions:
        left, right = region["start"], region["end"]
        if groups and left - groups[-1][1] < int(0.7 * RATE):
            groups[-1] = (groups[-1][0], right)
        else:
            groups.append((left, right))
    return groups


def replace_turn(events, start, stop, voiced_end, previous, incoming, checked_at):
    """Replace a single-language interval or refine an existing out-and-back pair."""
    left, right = start, stop
    changes = [e for e in events if e["type"] == "switch"]
    for entry, back in zip(changes, changes[1:]):
        if (entry["from"], entry["to"], back["to"]) != (previous, incoming, previous):
            continue
        old_start, old_stop = entry["boundary_s"], back["boundary_s"]
        if old_start >= stop or old_stop <= start:
            continue
        # A cut inside voiced speech can already protect the first returning
        # word. Move a confirmed return only within the pause after the phrase.
        if not voiced_end <= old_stop <= stop + 0.15 or abs(old_start - start) > 3:
            return False
        left, right = min(left, old_start), max(right, old_stop)
        checked_at = max(checked_at, entry["confirmed_at_s"], back["confirmed_at_s"])
        break

    # Keep unrelated audio chunks, warning flags, and leading/trailing silence.
    left_index = next((i for i, e in enumerate(events) if e["type"] == "span"
                       and e["language"] == previous and e["start_s"] < left <= e["end_s"]), None)
    right_index = next((i for i, e in enumerate(events) if e["type"] == "span"
                        and e["language"] == previous and e["start_s"] <= right < e["end_s"]), None)
    if left_index is None or right_index is None or left_index > right_index:
        return False
    affected = events[left_index:right_index + 1]
    directions = [(e["from"], e["to"]) for e in affected if e["type"] == "switch"]
    if directions not in ([], [(previous, incoming), (incoming, previous)]):
        return False
    spans = [e for e in affected if e["type"] == "span"]
    # Two adjacent out-and-back proposals may share an already revised inner
    # span. Keep its established decode window and evaluate other candidates.
    if any("decode_end_s" in span for span in spans):
        return False
    if any(first["end_s"] != second["start_s"] for first, second in zip(spans, spans[1:])):
        return False

    def switch(source, dest, at):
        return {"type": "switch", "from": source, "to": dest, "boundary_s": at,
                "confirmed_at_s": checked_at}

    events[left_index:right_index + 1] = [
        {**spans[0], "end_s": start}, switch(previous, incoming, start),
        {"type": "span", "language": incoming, "start_s": start, "end_s": stop,
         "unconfirmed_change": False, "decode_end_s": min(voiced_end + 0.12, stop)},
        switch(incoming, previous, stop), {**spans[-1], "start_s": stop},
    ]
    return True


def refine_short_turns(events, votes, total, read_range, lid):
    # The regular router needs two successive votes to switch. Speech ending
    # in silence may get just one. Look only at a return to an established
    # language, with an independently strong vote for the intervening language.
    runs = [(lang, [time for time, _ in items]) for lang, items in groupby(votes, key=lambda v: v[1])]
    for (prev, before), (lang, during), (ret, after) in zip(runs, runs[1:], runs[2:]):
        if prev != ret or prev not in LANGUAGES or lang not in LANGUAGES:
            continue
        longest_gap = max(during[0] - before[-1], after[0] - during[-1])
        if during[-1] - during[0] > 2 * WINDOW or longest_gap > 2 * WINDOW:
            continue
        left = max(0, during[0] - 2 * WINDOW - 2 * HOP)
        right = min(total, after[0] + HOP)
        pcm = read_range(left, right)
        groups = speech_groups(lid.speech_regions(pcm))
        candidates = []
        for (onset, offset), (following, _) in zip(groups[1:], groups[2:]):
            # The incoming phrase must explain the strong vote, and the next
            # speech must already be audible at the returning-language vote.
            duration = offset - onset
            if duration > 2 * WINDOW or following + left >= after[0]:
                continue
            overlap = max(min(offset + left, t) - max(onset + left, t - WINDOW) for t in during)
            if overlap < min(duration, HOP) // 2:
                continue
            candidates.append((overlap, onset, offset, following))
        for _, onset, offset, following in sorted(candidates, reverse=True)[:2]:
            pad = RATE // 10
            phrase = pcm[2 * (onset - pad):2 * (offset + pad)]
            if not lid.supports_phrase(phrase, lang):
                continue
            start = (left + onset - pad) / RATE
            stop = (left + following - pad) / RATE
            if replace_turn(events, start, stop, (left + offset) / RATE, prev, lang, right / RATE):
                break
