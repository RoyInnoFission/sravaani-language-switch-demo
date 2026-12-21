"""Replay the same long session through the running local site, without recording."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from time import perf_counter
from urllib.request import urlopen, Request
from uuid import uuid4
import numpy as np
from benchmarks.focus_panel import panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18285)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    page = urlopen(url).read()
    assert b'data-classic="on"' in page and b'X-Draft-Offset' in page
    owner = str(uuid4())

    def post(action, seq=0, data=b"", offset=None):
        headers = {"Origin": url, "X-Stream-Id": owner, "X-Sequence": str(seq),
                   "X-Speech-Check": "guard", "X-Live-Preview": "on",
                   "X-Endpoint-Context": "faq", "X-Language": "auto"}
        if offset is not None:
            headers["X-Draft-Offset"] = str(offset)
        req = Request(url+"/api/"+action, data, headers)
        return json.load(urlopen(req, timeout=45))

    a,b,c = panel()
    clips = [a[0]]+[b[2],a[1],a[2],c[3],a[6],a[8]]*4
    if args.quick:
        clips = clips[:3]
    signal = np.concatenate([np.pad(x,(0,40000)) for x,_ in clips])
    post("start")
    start = perf_counter()
    try:
        with ThreadPoolExecutor(2) as workers:
            turns, latest, seq = [], 0, 0
            for i,pos in enumerate(range(0,len(signal),7680)):
                block = signal[pos:pos+7680]
                pending = workers.submit(post,"draft",i,block.tobytes(),pos)
                for j in range(0,len(block),2560):
                    result = post("audio",seq,block[j:j+2560].tobytes())
                    seq += 1
                    if args.port == 18286 and result.get("live_preview"):
                        assert result["preview_turn_id"] >= 1
                    turns.extend(result["turns"])
                change = pending.result()
                assert change["through"] == pos+len(block)
                assert "receipt" not in change
                if change["rows"]:
                    latest = change["rows"][-1]["start"]/16000
                if i%60==0:
                    print("processed",change["through"]/16000,"latest word",round(latest,2),flush=True)
            draft = post("draft-end",i+1,offset=len(signal))
            result = post("finish",seq)
            turns.extend(result["turns"])
            print("total seconds",draft["through"]/16000,"latest word",latest,
                  "normal turns",len(turns),"wall seconds",round(perf_counter()-start,2))
            assert draft["through"]==len(signal) and latest>(14 if args.quick else 110)
            assert turns and turns[0]["endpoint_s"]<20
    finally:
        post("release")


if __name__=="__main__":
    main()
