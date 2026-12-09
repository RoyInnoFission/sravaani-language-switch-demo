"""Score the frozen references against the unmodified demo's JSON output."""
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parent

def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))

def words(text):
    text = unicodedata.normalize("NFC", text).replace("\u200d","").replace("\u200c","")
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text).split()

def main():
    data = read("references.json")
    rows = {Path(r["file"]).stem:r for r in read("predictions.json")["recordings"]}
    assert set(rows) == {r["clip"] for r in data}
    report = []
    for clip in data:
        events = rows[clip["clip"]]["events"]
        predicted = [(i,e) for i,e in enumerate(events) if e["type"]=="switch"]
        refs = clip["references"]
        available = set(range(len(refs)))
        unused = set(i for i,_ in predicted)
        pairs = {}
        edges = sorted((abs(e["boundary_s"]-r["clip_s"]),j,i) for j,r in enumerate(refs)
                       for i,e in predicted if (e["from"],e["to"])==(r["from"],r["to"]))
        # First count one-to-one direction matches at ±0.5 s. Associate
        # remaining predictions to nearby references separately to describe
        # timing errors. They still count as misses at the primary tolerance.
        for error, j, i in edges:
            if error<=2 and j in available and i in unused:
                available.remove(j)
                unused.remove(i)
                pairs[j]=i
        checks=[]
        for j,r in enumerate(refs):
            idx=pairs.get(j)
            pred=events[idx] if idx is not None else None
            first=None
            if pred:
                for event in events[idx+1:]:
                    if event["type"]=="switch":
                        break
                    tokens=words(event.get("text") or "")
                    if event["language"]==r["to"] and tokens:
                        first=tokens[0]
                        break
            error=round(pred["boundary_s"]-r["clip_s"],4) if pred else None
            containing=[e for e in events if e["type"]=="span" and e["start_s"]<=r["clip_s"]<e["end_s"]]
            spellings = {w for form in r["accepted"] for w in words(form)}
            checks.append({**r,"predicted_s":pred["boundary_s"] if pred else None,
                           "signed_error_s":error,"within_half_second":error is not None and abs(error)<=0.5,
                           "recognized_first":first,"correct_routed_first_word":first in spellings,
                           "word_present_in_span_covering_reference":any(spellings.intersection(words(e.get("text") or "")) for e in containing)})
        report.append({"clip":clip["clip"],"duration_s":clip["end"]-clip["start"],"checks":checks,
                       "confirmed_switches":len(predicted),"other_predictions":[events[i] for i in sorted(unused)],
                       "unconfirmed_warnings":sum(e.get("unconfirmed_change",False) for e in events)})
    checks = [c for case in report for c in case["checks"]]
    intra = [c for c in checks if c["mid_sentence"]]
    tp = sum(c["within_half_second"] for c in checks)
    npred = sum(r["confirmed_switches"] for r in report)
    summary = {"recordings":len(report),"original_recordings":len({r["source"] for r in data}),
               "reference_changes":len(checks),"within_half_second":tp,"confirmed_predictions":npred,
               "unmatched_predictions_at_half_second":npred-tp,
               "unassociated_predictions_at_two_seconds":sum(len(r["other_predictions"]) for r in report),
               "mid_sentence_reference_changes":len(intra),"mid_sentence_within_half_second":sum(c["within_half_second"] for c in intra),
               "correct_first_words":sum(c["correct_routed_first_word"] for c in checks),
               "mid_sentence_correct_first_words":sum(c["correct_routed_first_word"] for c in intra),
               "control_false_switches":sum(r["confirmed_switches"] for r in report if not r["checks"])}
    (ROOT/"scorecard.json").write_text(json.dumps({"summary":summary,"per_clip":report},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
