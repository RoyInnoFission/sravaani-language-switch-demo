"""Timestamp-based HTTP replay. Run against the local adaptive microphone server."""
import argparse
from time import perf_counter, sleep
import numpy as np
import json
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4
import wave


def clip(path):
    with wave.open(str(path), "rb") as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2)
        return f.readframes(f.getnframes())


def replay(port, clips, timings, expected=None, gap_ms=5000, pace_overlap=False):
    origin = f"http://127.0.0.1:{port}"
    owner = str(uuid4())
    seq = 0
    sent = 0
    intervals = []
    events = []
    draft = None

    def post(action, data=b""):
        headers = {"Origin": origin, "X-Stream-Id": owner, "X-Sequence": str(seq),
                   "X-Speech-Check": "guard", "X-Live-Preview": "on",
                   "X-Endpoint-Context": "faq", "X-Language": "auto"}
        with urlopen(Request(origin+"/api/"+action, data, headers), timeout=90) as response:
            return json.load(response)

    try:
        assert not post("start").get("setup_required")
        for label, path in clips:
            pcm = path if isinstance(path, bytes) else clip(path)
            start_time = perf_counter()
            first_preview = None
            final_ms = None
            overlap_packets = []
            intervals.append((label, sent/32000, (sent+len(pcm))/32000))
            data = pcm + bytes(gap_ms * 32)
            for offset in range(0, len(data), 5120):
                chunk = data[offset:offset+5120]
                if pace_overlap and label == "all three":
                    due = start_time+(offset+len(chunk))/32000
                    sleep(max(0., due-perf_counter()))
                before = perf_counter()
                result = post("audio", chunk)
                timings["packet"].append(1000*(perf_counter()-before))
                if label == "all three":
                    overlap_packets.append(timings["packet"][-1])
                    if first_preview is None and (result.get("live_preview") or {}).get("text"):
                        first_preview = round(1000*(perf_counter()-start_time))
                    if result["turns"]:
                        final_ms = round(1000*(perf_counter()-start_time))
                if result["turns"]:
                    timings["replay_to_final"].append(1000*(perf_counter()-start_time))
                seq += 1
                sent += len(chunk)
                if draft is None and (result.get("live_preview") or {}).get("text"):
                    draft = sent/32
                events.extend(result["turns"])
            if overlap_packets:
                print("Overlap replay ms", "paced" if pace_overlap else "unpaced",
                      "duration, preview, final, packet p50/p95/max", len(pcm)//32,
                      first_preview, final_ms, np.percentile(overlap_packets,[50,95,100]).round().tolist(),
                      flush=True)
        events.extend(post("finish")["turns"])
        print("Initial draft at input ms", draft)
        mismatches = []
        for index, (label, start, end) in enumerate(intervals):
            hits = [t for t in events if start <= t["last_speech_s"] <= end+.35]
            print(label, [(t["speaker"]["status"], bool(t.get("receipt"))) for t in hits], flush=True)
            for hit in hits:
                info = hit["speaker"]
                if info.get("model_scores"):
                    print("Opening examples", info["opening_examples"], "scores", info["model_scores"])
            if label == "all three" and hits:
                earlier = [t for t in events if intervals[1][1] <= t["last_speech_s"] <= intervals[1][2]+.35]
                caller_words = {w for t in earlier for w in t["transcript"].split()}
                overlap_words = [w for t in hits for w in t["transcript"].split()]
                print("Overlap caption", " ".join(overlap_words).encode("unicode_escape").decode())
                print("Overlap words matching earlier caller transcript", sum(w in caller_words for w in overlap_words),
                      "of", len(overlap_words))
            if expected is not None and expected[index] is not None:
                if bool(hits) != expected[index]:
                    mismatches.append(label)
                assert all(t["transcript"].strip() for t in hits), label
        assert not mismatches, mismatches
        for turn in events:
            assert turn["speaker"]["accepted"]
            assert bool(turn.get("receipt")) == bool(turn["speaker"]["voice_match"] and turn["speaker"]["reference_ready"])
            assert any(a <= turn["last_speech_s"] <= b+.35 for _, a, b in intervals)
    finally:
        post("release")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18271)
    parser.add_argument("--long-bengali", action="store_true")
    parser.add_argument("--interruptions", action="store_true")
    args = parser.parse_args()
    root = Path(".local-demo/gold-eval-2026-12-18/cases")
    timings = dict(packet=[], replay_to_final=[])
    if args.interruptions:
        root = Path(".local-demo/multispeaker-holdout")
        a, b, c = [[clip(p) for p in sorted(root.glob(f"*-{s}-*.wav"))]
                   for s in ("647", "834", "725")]
        x, y = [np.frombuffer(p, "<i2").astype(np.int32) for p in (b[1], c[1])]
        size = min(len(x), len(y), 48000)
        crowd = ((x[:size]+y[:size])//2).astype("<i2").tobytes()
        sequence = [("opening", a[0]), ("other A", b[0]), ("other B", c[0]),
                    ("crowd", crowd), ("return", a[2]), ("caller", a[1]),
                    ("crowd again", crowd), ("other A again", b[2]),
                    ("return again", a[0]), ("last", a[2])]
        replay(args.port, sequence, timings,
               expected=[True, False, False, False, True, True, False, False, True, True], gap_ms=1200)
        return
    if args.long_bengali:
        root = Path(".local-demo/multispeaker-holdout")
        a, b = [sorted(root.glob(f"*-{s}-*.wav")) for s in ("647", "834")]
        paths = [a[0], a[2], a[1], b[0], a[0], a[1], a[2], b[1], a[0], a[2]]
        replay(args.port, [(f"{i+1} {p.stem}", p) for i, p in enumerate(paths)], timings,
               expected=[p in a for p in paths])
        return
    for session in ("MTG_32000-Rachel", "MTG_32006-Ron"):
        print(session, flush=True)
        replay(args.port, [(name, root/f"{session}-{name}.wav") for name in (
            "brief-00", "other-00", "genuine-00", "genuine-01", "brief-01",
            "other-01", "genuine-02", "other-02", "other-03")], timings)
    root = Path(".local-demo/multispeaker-holdout")
    for speaker, other in (("647", "834"), ("384", "725")):
        a, b = [sorted(root.glob(f"*-{s}-*.wav")) for s in (speaker, other)]
        replay(args.port, [(p.stem, p) for p in (a[0], b[2], a[2], a[1], b[0])], timings)
    for name, values in timings.items():
        if values:
            print(name, len(values), np.percentile(values, [50, 95, 99]).round(1).tolist())


if __name__ == "__main__":
    main()
