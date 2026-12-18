"""Compare the frozen pre-change microphone implementation on the same Indic fixtures."""
import importlib.util
import json
from pathlib import Path
import subprocess

from acoustic_classifier import ROOT, LAB, read_wav
from evaluate_multilingual import changes


def main():
    revision = "d009ee8f4a4e551aae61c10d78c8821514bf792a"
    source = subprocess.check_output(["git", "show", revision+":playback/live_decoder.py"], cwd=ROOT)
    path = ROOT / ".local-demo/english/baseline_live_decoder.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("baseline_live_decoder",path)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    model = baseline.LiveModel()
    rows = []
    for row in json.loads((LAB/"references.json").read_text(encoding="utf8")):
        pcm = read_wav(LAB/"audio"/(row["id"]+".wav"))
        spans = baseline.Stream(model,row["lang"]).feed(pcm.tobytes(),final=True)["committed"]
        predicted = changes(spans,row["lang"])
        used = set()
        tp = 0
        for ref in row["references"]:
            candidates = [(abs(at-ref["at"]),i) for i,(at,old,new) in enumerate(predicted)
                          if i not in used and (old,new)==(ref["from"],ref["to"])]
            if candidates and min(candidates)[0] <= .5:
                used.add(min(candidates)[1]); tp += 1
        rows.append(dict(id=row["id"],kind=row["kind"],changes=predicted,tp=tp,
                         fp=len(predicted)-tp,fn=len(row["references"])-tp))
    report = dict(revision=revision,recordings=rows,
        control_false_switches=sum(r["fp"] for r in rows if r["kind"]=="control"),
        natural={k:sum(r[k] for r in rows if r["kind"]=="mixed") for k in ("tp","fp","fn")})
    (ROOT/"assets/live-baseline-comparison.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in report.items() if k!='recordings'}),flush=True)


if __name__ == "__main__":
    main()
