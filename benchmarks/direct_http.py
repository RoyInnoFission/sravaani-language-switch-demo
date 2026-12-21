"""Local mixed-start test of separate browser streams. Never logs words."""
from concurrent.futures import ThreadPoolExecutor
import json
from time import perf_counter, sleep
from urllib.request import urlopen, Request
from uuid import uuid4
import numpy as np
from benchmarks.focus_panel import panel

URL = "http://127.0.0.1:18283"


def main():
    page = urlopen(URL).read()
    assert b"Unverified" in page and b"queueDraft(s, part)" in page
    owner = str(uuid4())

    def post(action, seq=0, data=b""):
        headers = {"Origin": URL, "X-Stream-Id": owner, "X-Sequence": str(seq),
                   "X-Speech-Check": "guard", "X-Live-Preview": "on",
                   "X-Endpoint-Context": "faq", "X-Language": "auto"}
        return json.load(urlopen(Request(URL+"/api/"+action, data, headers), timeout=45))

    a, b, _ = panel()
    mix = ((a[0][0][:48000].astype(float)+b[0][0][:48000])/2).astype("<i2")
    x = np.concatenate([mix, np.zeros(16000, "<i2"), a[0][0], np.zeros(16000, "<i2")])
    post("start")
    start = perf_counter()

    def send(draft):
        step = 7680 if draft else 2560
        first = None
        words = []
        receipts = 0
        timings = []
        for seq, pos in enumerate(range(0, len(x), step)):
            chunk = x[pos:pos+step]
            sleep(max(0, start+(pos+len(chunk))/16000-perf_counter()))
            t = perf_counter()
            result = post("draft" if draft else "audio", seq, chunk.tobytes())
            timings.append(1000*(perf_counter()-t))
            if draft:
                assert set(result) == {"replace_from", "rows", "through"}
                words = [w for w in words if w["start"] < result["replace_from"]]+result["rows"]
                if first is None and words:
                    first = round((perf_counter()-start)*1000)
            else:
                receipts += sum(bool(turn.get("receipt")) for turn in result["turns"])
        result = post("draft-end" if draft else "finish", seq+1)
        if draft:
            assert result["through"] == len(x)
            assert first is not None and first < 3000
            print("draft first ms", first, "samples", result["through"], "words", len(words))
        else:
            print("guard passed ms", result["speaker_timing"]["passed_ms"], "receipts",
                  receipts+sum(bool(t.get("receipt")) for t in result["turns"]))
        print("draft" if draft else "guard", "p50/95/99", np.percentile(timings,[50,95,99]).round())

    try:
        with ThreadPoolExecutor(2) as workers:
            list(workers.map(send, [True, False]))
    finally:
        post("release")


if __name__ == "__main__":
    main()
