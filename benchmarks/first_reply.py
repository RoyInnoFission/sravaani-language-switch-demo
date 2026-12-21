"""Paced two-reader ASR demo check. Prints only timing and decision metadata."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

import soundfile as sf


def replay(directory, port, handoffs=False):
    origin = f"http://127.0.0.1:{port}"
    owner = str(uuid4())
    seq = 0

    def post(action, data=b""):
        headers = {"Origin": origin, "X-Stream-Id": owner, "X-Sequence": str(seq),
                   "X-Speech-Check": "guard", "X-Live-Preview": "on",
                   "X-Endpoint-Context": "faq", "X-Language": "auto"}
        with urlopen(Request(origin+"/api/"+action, data, headers), timeout=60) as response:
            return json.load(response)

    clips = (("A", "844424930777901"), ("B", "844424931278634"),
             ("A", "844424930907867"), ("A", "844424930907820"),
             ("B", "844424931278634"), ("A", "844424930777901"))
    def crop(stem):
        samples, rate = sf.read(next(directory.glob(stem+"-*.wav")), dtype="int16")
        assert rate == 16000 and samples.ndim == 1
        return samples[16000:25600].tobytes()

    if handoffs:
        a, b, confirm = (crop(stem) for _, stem in clips[:3])
        gap = bytes(350*32)
        clips = [("A", a), ("A2", confirm), ("ABA350", a+gap+b+gap+a), ("ABA0", a+b+a)]
    post("start")
    sent = 0
    try:
        for label, stem in clips:
            data = (stem if handoffs else crop(stem)) + bytes(5*32000)
            started = monotonic()
            draft = None
            print(label, "start_s", sent/32000, flush=True)
            for offset in range(0, len(data), 8000):
                chunk = data[offset:offset+8000]
                sleep(max(0, started+(offset+len(chunk))/32000-monotonic()))
                result = post("audio", chunk)
                sent += len(chunk)
                seq += 1
                elapsed = round(1000*(monotonic()-started))
                if draft is None and (result.get("live_preview") or {}).get("text"):
                    draft = elapsed
                    print("draft_ms", draft, flush=True)
                for turn in result["turns"] + result["rejected_turns"]:
                    print("last_speech_s", turn["last_speech_s"], "returned_ms", elapsed,
                          turn["speaker"]["status"], turn["speaker"].get("probe_ms"), flush=True)
            if "attribution" in result:
                print("private ASR", result["attribution"], flush=True)
        print("flush finals", len(post("finish")["turns"]))
        seq += 1
    finally:
        post("release")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=18265)
    parser.add_argument("--handoffs", action="store_true")
    args = parser.parse_args()
    replay(args.directory, args.port, args.handoffs)
