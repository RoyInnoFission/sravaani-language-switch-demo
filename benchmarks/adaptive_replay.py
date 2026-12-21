"""Timestamp-based HTTP replay. Run against the local adaptive microphone server."""
import argparse
from time import perf_counter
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


def replay(port, clips, timings):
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
            pcm = clip(path)
            start_time = perf_counter()
            intervals.append((label, sent/32000, (sent+len(pcm))/32000))
            data = pcm + bytes(160000)  # Exceed the longest unfinished-thought pause.
            for offset in range(0, len(data), 5120):
                chunk = data[offset:offset+5120]
                before = perf_counter()
                result = post("audio", chunk)
                timings["packet"].append(1000*(perf_counter()-before))
                if result["turns"]:
                    timings["replay_to_final"].append(1000*(perf_counter()-start_time))
                seq += 1
                sent += len(chunk)
                if draft is None and (result.get("live_preview") or {}).get("text"):
                    draft = sent/32
                events.extend(result["turns"])
        events.extend(post("finish")["turns"])
        print("Initial draft at input ms", draft)
        for label, start, end in intervals:
            hits = [t for t in events if start <= t["last_speech_s"] <= end+.35]
            print(label, [(t["speaker"]["status"], bool(t.get("receipt"))) for t in hits], flush=True)
        for turn in events:
            assert turn["speaker"]["accepted"]
            assert bool(turn.get("receipt")) == bool(turn["speaker"]["voice_match"] and turn["speaker"]["reference_ready"])
            assert any(a <= turn["last_speech_s"] <= b+.35 for _, a, b in intervals)
    finally:
        post("release")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18271)
    args = parser.parse_args()
    root = Path(".local-demo/gold-eval-2026-12-18/cases")
    timings = dict(packet=[], replay_to_final=[])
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
