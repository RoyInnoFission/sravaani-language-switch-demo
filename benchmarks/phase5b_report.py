"""Display aggregate telemetry only. No transcript, clip or identity output."""
from pathlib import Path
import json
import statistics

ROOT=Path(".local-demo/phase5b")


def report(data):
    print("Replay s", data["seconds"], "elapsed s", round(data["elapsed"],1))
    print("Arm  active paced cpu ram lateMs lateRunS drainMs packet draft endpoint text worker ref samePCM sameText")
    for r in data["runs"]:
        def percentiles(key):
            return "/".join(str(round(x)) for x in r[key]) or "-"
        print(r["arm"],*(round(r[k],3 if k in ("active","sustained") else 1)
                         for k in ("active","sustained","cpu","ram","peak","sustained_queue","drain")),
              *(percentiles(k) for k in ("packet","partial","endpoint","text","worker")),
              r["reference"],r.get("same_wave","-"),r.get("same_text","-"))
    print("Values below are per-run means. Profile triples are calls/wall ms/thread CPU ms.")
    for a in "SRABCDE":
        rows=[x for x in data["runs"] if x["arm"]==a]
        if not rows:
            continue
        def mean(f):
            return statistics.mean(f(x) for x in rows)
        print(a, "active", round(mean(lambda x:x["active"]),3),
              "text/final",[(sum(c[1] for c in x["outputs"]),sum(c[2] for c in x["outputs"])) for x in rows],
              "restored",[x["trace"].get("restored",0) for x in rows])
        for model in ["SraVaani encoder","Vox neural","ECAPA","WeSpeaker","pyannote","Smart Turn","Silero",
                      "decode bn early","decode bn proposal","decode bn precision","decode en check"]:
            if any(model in x["profile"] for x in rows):
                print(model,"/".join(str(round(mean(lambda x:x["profile"].get(model,[0,0,0])[i]))) for i in range(3)))


if __name__=="__main__":
    for name in ("paired","extra"):
        path=ROOT/(name+".json")
        if path.exists():
            result=json.loads(path.read_text("utf8"))
            report(result)
            if name=="extra":
                print("Vox two vs one",result["vox_seconds"],result["max_abs"])
                print("Short n/text/final",result["short"])
