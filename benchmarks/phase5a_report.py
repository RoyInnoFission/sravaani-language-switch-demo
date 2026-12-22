"""Print only aggregate results from a completed Phase 5A replay."""
from collections import Counter
from pathlib import Path
import json

import numpy as np


def report(data):
    print("Sources", data["unique"], "seconds per arm", data["seconds"],
          "elapsed",data["elapsed"],"process peak MiB",data["peak"])
    print("Arm | RTF | CPU % | max sampled MiB | delay n | p50 | p95 | max late | end drain p95 | active | anchors | windows")
    for k,v in data["arms"].items():
        rows=v["rows"]
        times=[t for x in rows for t in x["delays"]]
        ready=sum(x["reference"] in ("ready","two frozen") for x in rows if x["kind"]=="other")
        print(k,round(sum(x["work"] for x in rows)/data["seconds"],3),
              round(100*v["cpu"]/v["wall"],1),max(x["ram"] for x in rows),len(times),
              *(np.round(np.percentile(times,[50,95])).astype(int) if times else ["-","-"]),
              round(max(x["backlog_ms"] for x in rows)),round(np.percentile([x["finish_ms"] for x in rows],95)),
              sum(x["active"] for x in rows),ready,sum(x["windows"] for x in rows),sep=" | ")
    kinds=list(dict.fromkeys(x["kind"] for x in rows))
    print("Arm |", " | ".join(kinds))
    for k,v in data["arms"].items():
        def cell(kind):
            items=[x for x in v["rows"] if x["kind"]==kind]
            return f'{sum(x["texts"] for x in items)}/{sum(x["final"] for x in items)}'
        print(k,*map(cell,kinds),sep=" | ")
        print(dict(Counter(t for x in v["rows"] for t in x["reasons"])))
    print("Calls / wall ms / calling thread CPU ms")
    models=sorted({key[:-6] for v in data["arms"].values() for key in v["profile"] if key.endswith(" calls")})
    for name in models:
        def cell(p):
            return "/".join(str(round(p[name+" "+unit])) for unit in ["calls","ms","cpu"]) if name+" calls" in p else "-"
        print(name,*(cell(v["profile"]) for v in data["arms"].values()),sep=" | ")


if __name__=="__main__":
    report(json.loads(Path(".local-demo/phase5a/replay.json").read_text("utf8")))
