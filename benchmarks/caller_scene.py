"""Fixed public speaker scenes, no waveform persistence or transcript output."""
import json
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

from benchmarks.caller_calibration import samples
from benchmarks.target_panel import words, errors, read


def run(port=18271):
    root = f"http://127.0.0.1:{port}"
    clips = samples("32005", {"Linda", "Sarah"})
    noise = Path(".local-demo/gold-eval-2026-12-18/cases")
    totals = {}

    for a, b in [("Linda", "Sarah"), ("Sarah", "Linda")]:
        owner = str(uuid4())
        seq = 0

        def post(action, data=b""):
            headers = {"Origin": root, "X-Stream-Id": owner, "X-Sequence": str(seq),
                       "X-Speech-Check": "guard", "X-Endpoint-Context": "faq"}
            with urlopen(Request(root+"/api/"+action, data, headers), timeout=90) as response:
                return json.load(response)

        def send(key, x, ref=""):
            nonlocal seq
            payload = bytes(4800)+x.astype("<i2").tobytes()+bytes(160000)
            turns = []
            for i in range(0, len(payload), 5120):
                turns.extend(post("audio", payload[i:i+5120])["turns"])
                seq += 1
            verified = [t for t in turns if t.get("receipt")]
            hyp = words(" ".join(t["transcript"] for t in verified))
            gold = words(ref)
            totals.setdefault(key, []).append([bool(turns), bool(verified), errors(gold, hyp) if gold else 0,
                                               len(gold)])
            print(a, key, len(turns), len(verified), flush=True)

        assert not post("start").get("setup_required")
        try:
            for x, _ in clips[a][:3]:
                send("opening", x)
            for x, ref in clips[a][3:6]:
                send("clean", x, ref)
            for x, _ in clips[b][:3]:
                send("secondary", x)
            for ratio in (1, 2):
                for (x, ref), (other, _) in zip(clips[a][3:6], clips[b][3:6]):
                    y = np.resize(other.astype(float), len(x))
                    y *= ratio*np.std(x)/max(1., np.std(y))
                    mix = (x+y)/max(1., np.max(np.abs(x+y))/32000)
                    send("equal" if ratio == 1 else "louder", mix, ref)
            for path in sorted(noise.glob("MTG_32000-Rachel-noise-*-0.wav")):
                send("noise", read(path))
            t = np.arange(32000)/16000
            send("synthetic_chord", sum(1500*np.sin(2*np.pi*f*t) for f in (220, 277, 330)))
            post("finish")
        finally:
            post("release")
    for name, rows in totals.items():
        print(name, len(rows), np.sum(rows, axis=0).tolist())


if __name__ == "__main__":
    run()
