"""Replay both local systems on the locked audio and report paired event and word outcomes."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from data import HERE, AUDIO, OLD, read, save

ROOT=HERE.parents[1]
sys.path.insert(0,str(OLD))
from setup_eval import digest,snapshot
from score_local import correspond
from score import words

def verify():
    refs=read("references.json")
    fit=read("fit.json")
    assert digest(HERE/"references.json")==(HERE/"references.sha256").read_text().strip()
    assert digest(HERE/"probe.npz")==fit["probe_sha256"]
    assert digest(ROOT/"acoustic_classifier.py")==fit["classifier_sha256"]
    assert snapshot()==json.loads((OLD/"detector-lock.json").read_bytes())
    included={r["speaker"] for r in refs}
    reserved=set(fit["heldout_speakers"])
    assert included.issubset(reserved) and reserved-included in (set(),{"934"})
    assert not set(fit["heldout_speakers"]).intersection(fit["train_speakers"]+fit["calibration_speakers"])
    assert not set(fit["train_ids"]+fit["calibration_ids"]).intersection(r["id"] for r in refs)
    for r in refs:assert digest(AUDIO/(r["id"]+".wav"))==r["sha256"]
    return refs

def evaluate(refs,preds):
    recs={Path(r["file"]).stem:r for r in preds["recordings"]}
    assert set(recs)=={c["id"] for c in refs}
    rows=[]
    for c in refs:
        events=recs[c["id"]]["events"]
        changes=[(i,e) for i,e in enumerate(events) if e["type"]=="switch"]
        referenced=c["references"]
        assert len({(r["from"],r["to"]) for r in referenced})==len(referenced)
        matches={}
        for j,r in enumerate(referenced):
            candidates=[(abs(e["boundary_s"]-r["at"]),i) for i,e in changes
                        if e["from"]==r["from"] and e["to"]==r["to"]]
            if candidates and min(candidates)[0]<=2:matches[j]=min(candidates)[1]
        checks=[]
        if referenced:
            src=words(c["text"])
            ref=[{w} for w in src]
            for k,token in enumerate(words(c["quote"])):
                ref[c["quote_index"]+k].add(token)
            for r in referenced:
                ref[r["index"]].update(w for spelling in r["accepted"] for w in words(spelling))
            hyp=[word for e in events for word in words(e.get("text") or "")]
            aligned=correspond(ref,hyp)
            for j,r in enumerate(referenced):
                idx=matches.get(j)
                t=events[idx]["boundary_s"] if idx is not None else None
                first=None
                if idx is not None:
                    for e in events[idx+1:]:
                        if e["type"]=="switch":break
                        toks=words(e.get("text") or "")
                        if toks and e["language"]==r["to"]:
                            first=toks[0];break
                accepted={w for spelling in r["accepted"] for w in words(spelling)}
                at=aligned[r["index"]]
                checks.append({"word":r["accepted"][0],"from":r["from"],"to":r["to"],"reference_s":r["at"],
                               "predicted_s":t,"within_half_second":t is not None and abs(t-r["at"])<=.5,
                               "aligned_word":at,"exact_in_transcript":at in accepted,
                               "first_in_routed_span":first,"correct_routed_first":first in accepted,
                               "source_spelling_only":at==src[r["index"]] and at not in accepted})
        rows.append({"clip":c["id"],"speaker":c["speaker"],"kind":c["kind"],"seconds":c["seconds"],"checks":checks,
                     "changes":[{"from":e["from"],"to":e["to"],"at":e["boundary_s"]} for _,e in changes],
                     "extra_without_same_direction_reference_within_2s":len(changes)-len(matches),
                     "transcript":" ".join(e.get("text") or "" for e in events if e["type"]=="span")})
    mixed=[r for r in rows if r["checks"]]
    controls=[r for r in rows if not r["checks"]]
    all_checks=[k for r in mixed for k in r["checks"]]
    entries=[r["checks"][0] for r in mixed]
    returns=[r["checks"][1] for r in mixed if len(r["checks"])==2]
    tp=sum(k["within_half_second"] for k in all_checks)
    nref=len(all_checks)
    predictions=sum(len(r["changes"]) for r in rows)
    nmono=sum(len(r["changes"]) for r in controls)
    mono_dur=sum(r["seconds"] for r in controls)
    summary={"mixed":len(mixed),"controls":len(controls),"test_speakers":len({r["speaker"] for r in rows}),
             "control_seconds":mono_dur,"reference_switches":nref,"predicted_switches":predictions,"within_half_second":tp,
             "missed_at_half_second":nref-tp,"unmatched_predictions_at_half_second":predictions-tp,
             "recall":tp/nref,"precision":tp/predictions if predictions else None,"f1":2*tp/(nref+predictions),
             "correct_entry_boundaries":sum(k["within_half_second"] for k in entries),
             "correct_return_boundaries":sum(k["within_half_second"] for k in returns),
             "correct_both_boundaries":sum(len(r["checks"])==2 and all(k["within_half_second"] for k in r["checks"]) for r in mixed),
             "quotes_with_return":len(returns),"exact_entry_words":sum(k["exact_in_transcript"] for k in entries),
             "missed_exact_entry_words":len(entries)-sum(k["exact_in_transcript"] for k in entries),
             "exact_return_words":sum(k["exact_in_transcript"] for k in returns),
             "correctly_routed_first_words":sum(k["correct_routed_first"] for k in all_checks),
             "exact_words_at_timely_switch":sum(k["correct_routed_first"] and k["within_half_second"] for k in all_checks),
             "mono_false_switches":nmono,"mono_false_switches_per_hour":nmono*3600/mono_dur,
             "mixed_spurious_2s":sum(r["extra_without_same_direction_reference_within_2s"] for r in mixed)}
    return {"summary":summary,"recordings":rows}

def main():
    refs=verify()
    if "--score-only" not in sys.argv:
        args=[v for r in refs for v in ("--input",r["lang"],str((AUDIO/(r["id"]+".wav")).relative_to(ROOT)))]
        for name,script in (("baseline","demo.py"),("acoustic","acoustic_classifier.py")):
            subprocess.run([sys.executable,"-X","utf8",script,*args,"--json",str(HERE/(name+".json"))],cwd=ROOT,check=True)
    scores={n:evaluate(refs,read(n+".json")) for n in ("baseline","acoustic")}
    save("comparison.json",scores)
    for n,result in scores.items():print(n,json.dumps(result["summary"]),flush=True)
    verify()

if __name__=="__main__":main()
