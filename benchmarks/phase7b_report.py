"""Aggregate Phase 7B counters. Read only the local numeric experiment trace."""
import json
from pathlib import Path

from benchmarks.phase7a_report import percentiles
from playback.preservation_review import review_status

OUT=Path(".local-demo/phase7b/results.json")


def summarize(rows):
    eligible=[w for w in rows if w["name"]!="background" and not w["name"].startswith("ref")]
    result=dict(text=sum(bool(w["text"]) for w in eligible),
                premature=sum(w["early"] for w in eligible),
                fragmented=sum(bool(w["early"] and w["cuts"]>1) for w in eligible),
                splits=sum(bool(w["split"]) for w in eligible),
                missed=sum(w["lag"] is None for w in eligible),
                empty=sum(w["empty"] for w in rows),
                held=sum(w["text"]-w["final"] for w in rows),
                flags=[w["name"] for w in rows if any(c.get("status","").startswith("quarantine")
                                                      for c in w["checks"])])
    return result


def report():
    data=json.loads(OUT.read_text("utf8"))
    print("sessions",len(data["runs"]),"elapsed",data["elapsed"])
    for arm in sorted({r["arm"] for r in data["runs"]}):
        runs=[r for r in data["runs"] if r["arm"]==arm]
        rows=[w for r in runs for w in r["rows"]]
        print(arm,"sessions",len(runs),"cards with text",sum(w["text"] for w in rows),
              "released",sum(w["final"] for w in rows),"presence",sum(w["present"] for w in rows),
              "empty",sum(w["empty"] for w in rows),"enrolled",sum(r["anchors"] for r in runs))
    for r in data["runs"]:
        for w in r["rows"]:
            for c in w["checks"]:
                if c:
                    c["status"]=review_status(r["arm"],c)
        if r["name"]!="paired":
            print(r["arm"],r["name"],r["opening"],r["anchors"],r["activation"],
                  [(w["text"],w["cuts"],w["empty"],w["lag"]) for w in r["rows"]])
            continue
        print(r["arm"],r["activation"],r["opening"],r["trims"],summarize(r["rows"]))
        print("cpu ram active sustained queue peak decision finalize delivery",
              round(100*r["cpu"]/r["wall"]),round(r["ram"]),round(r["work"]/r["seconds"],3),
              round(r["wall"]/r["seconds"],3),percentiles(r["queue"]),max(r["queue"]),
              percentiles(r["compute"]),percentiles(r["finish"]),percentiles(r["delay"]))
        for w in r["rows"]:
            print(w["name"],w["text"],w["cuts"],w["lag"],w["gain"],
                  round(w["improvement"],2) if w.get("improvement") is not None and w["name"]!="quiet" else "-",
                  [(p["status"],p["margin"],p["agreement"],p["reset_agreement"]) for p in w["checks"] if p])


if __name__=="__main__":
    report()
