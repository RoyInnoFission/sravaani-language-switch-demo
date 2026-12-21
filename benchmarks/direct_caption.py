"""Compare local draft words with the gated stream on the same public clips."""
from time import perf_counter
import os
import numpy as np
from benchmarks.focus_panel import configure, panel
from benchmarks.focus_stream import run
from benchmarks.retry_replay import edits
from benchmarks.target_panel import words
from playback.turn_routing import TurnModel
from playback.speech_check import SpeechChecks
from pathlib import Path


def measure(model, audio, gold, tokenize=words):
    from playback.direct_caption import Draft
    draft = Draft(model.asr)
    timings, first, rows = [], None, {}
    for i in range(0, len(audio), 7680):
        packet = audio[i:i+7680].tobytes()
        t = perf_counter()
        result = draft.feed(packet, i+7680 >= len(audio))
        timings.append(1000*(perf_counter()-t))
        rows = {k:v for k,v in rows.items() if k < result["replace_from"]}
        for row in result["rows"]:
            rows[row["start"]] = row
        if first is None and any(row["text"] for row in rows.values()):
            first = round((i+len(packet)//2)/16+timings[-1])
    hyp = tokenize(" ".join(r["text"] for r in rows.values()))
    ref = tokenize(gold)
    errors, deleted = edits(ref, hyp)
    return dict(words=len(ref), errors=errors, deleted=deleted, blank=int(not hyp),
                first=int(bool(ref and hyp and ref[0] == hyp[0])), first_ms=first,
                packet_ms=np.percentile(timings, [50, 95, 99]).round().tolist())


def main():
    configure()
    os.environ["SRAVAANI_CALLER_FOCUS"] = "on"
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    a, b, c = panel()
    mixture = ((a[0][0][:48000].astype(float)+b[0][0][:48000])/2).astype("<i2")
    playlist = [("mixed", (mixture, "")), ("caller", a[0]), ("other", b[2]), ("return", a[1])]
    from playback.speaker_tracks import networks
    networks()
    run(model, checks, playlist)
    checks.work.shutdown()
    if os.getenv("MEASURE_DRAFT"):
        for name, (audio, gold) in playlist:
            print(name, measure(model, audio, gold), flush=True)
    if os.getenv("DRAFT_MALDA"):
        from benchmarks.malda_eval import rows, tokens
        from collections import Counter
        totals, delays = Counter(), []
        for audio, gold in rows(400):
            stats = measure(model, audio, " ".join(gold), tokens)
            delay = stats.pop("first_ms")
            stats.pop("packet_ms")
            if delay:
                delays.append(delay)
            totals.update(stats)
        print("Malda", dict(totals), "first draft ms", np.percentile(delays, [50, 95, 99]))


if __name__ == "__main__":
    main()
