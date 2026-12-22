"""Report paired aggregates only. Reads no audio, labels, embeddings or transcripts."""
from collections import Counter
import json
from pathlib import Path

OUT=Path(".local-demo/phase7a/result.json")


def percentiles(values):
    values=sorted(v for v in values if v is not None)
    if not values:
        return "—"
    def at(p):
        i=p*(len(values)-1)
        j=int(i)
        return round(values[j]+(i-j)*(values[min(j+1,len(values)-1)]-values[j]))
    return f"{at(.5)}/{at(.95)}"


def report():
    data=json.loads(OUT.read_text("utf8"))
    print("unique",data["n"],"elapsed",data["elapsed"])
    print("arm CPU% MiB RTF active/paced p50/p95 queue decision finalize text, max pending ms")
    for r in data["runs"]:
        if r["name"]!="paired":
            print(r["arm"],r["name"],"anchors",r["anchors"],
                  [(v["name"],v["vad"],v["text"],v["cuts"],v["empty"],v["lag"]) for v in r["rows"]])
            continue
        print(r["arm"],round(100*r["cpu"]/r["wall"]),round(r["ram"]),
              round(r["work"]/r["seconds"],3),round(r["wall"]/r["seconds"],3),
              *(percentiles(r[k]) for k in ("queue","compute","finish","delay")),r["pending"]/16)
        print("activation",r["activation"],"anchors",r["anchors"],"gate",dict(Counter(r["gate"])))
        print("case, VAD raw/ext/routed, text, presence, finals, cuts/early/empty, lag, gain, SI-SDR, improvement, reason")
        for row in r["rows"]:
            print(row["name"],"".join("-" if row[k] is None else str(int(row[k])) for k in ("raw","ext","vad")),
                  *(row[k] for k in ("text","present","final","cuts","early","empty","lag","gain")),
                  *(round(row[k],2) if row.get(k) is not None and not (row["name"]=="clean" and (k=="improvement" or not row["active"])) else "—" for k in ("sisdr","improvement")),row["reasons"])
        print("total model wall ms", {k:round(v[1]) for k,v in r["calls"].items()})
        print("source ranges",dict(Counter(p["source"] for e in r["trace"]+r["reread"] for p in e["ranges"])))


if __name__=="__main__":
    report()
