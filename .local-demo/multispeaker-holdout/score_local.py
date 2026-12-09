"""Count direction-correct boundaries and evaluate opening words in utterance context."""
import json
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from setup_eval import HERE
sys.path.insert(0,str(HERE.parent/"fresh-narration"))
import score as boundary_score

# Each quote is supplied in the corpus transcription's script. Specify the
# target script too so a retained word in the host script can be distinguished.
QUOTES={
    "725":(5,["मैंने","प्यार","किया"]),
    "834":(2,["मैं","भी","चौकीदार"]),
    "384":(8,["একলা","চলো","রে"]),
    "647":(1,["मन","की","बात"]),
}

def correspond(ref, hyp):
    """Minimum-edit word alignment; give exact target or source spelling equal cost."""
    table=[[0]*(len(hyp)+1) for _ in range(len(ref)+1)]
    for i in range(len(ref)+1):table[i][0]=i
    for j in range(len(hyp)+1):table[0][j]=j
    trace={}
    for i,r in enumerate(ref,1):
        for j,h in enumerate(hyp,1):
            cost,step=min((table[i-1][j-1]+(h not in r),0),(table[i-1][j]+1,1),(table[i][j-1]+1,2))
            table[i][j]=cost
            trace[i,j]=step
    aligned=[None]*len(ref)
    i,j=len(ref),len(hyp)
    while i and j:
        step=trace[i,j]
        if step==0:aligned[i-1]=hyp[j-1]
        if step!=2:i-=1
        if step!=1:j-=1
    return aligned

def main():
    boundary_score.ROOT=HERE
    with redirect_stdout(StringIO()):
        boundary_score.main()
    read=boundary_score.read
    words=boundary_score.words
    data=read("references.json")
    preds={Path(r["file"]).stem:r for r in read("predictions.json")["recordings"]}
    summary=read("scorecard.json")
    kept=host=0
    for case,row in zip(data,summary["per_clip"],strict=True):
        assert case["clip"]==row["clip"]
        row["speaker"]=case["speaker"]
        if not row["checks"]:continue
        first,quote=QUOTES[case["speaker"]]
        src=words(case["source_text"])
        ref=[{s} for s in src]
        for k,w in enumerate(quote):ref[first+k].update(words(w))
        pred=preds[case["clip"]]
        hyp=[w for ev in pred["events"] for w in words(ev.get("text") or "")]
        aligned=correspond(ref,hyp)
        for check,idx in zip(row["checks"],(first,first+len(quote)),strict=True):
            expect={t for spelling in check["accepted"] for t in words(spelling)}
            assert expect.intersection(ref[idx]),(case["speaker"],idx,src[idx],expect)
            actual=aligned[idx]
            check["aligned_transcript_word"]=actual
            status="exact" if actual in expect else "exact_source_spelling_only" if actual==src[idx] else "substituted" if actual else "omitted_in_alignment"
            check["transcript_first_word"]=status
            kept+=status=="exact"
            host+=status=="exact_source_spelling_only"
    s=summary["summary"]
    s["speakers"]=len({r["speaker"] for r in data})
    s["mixed_recordings"]=sum(bool(r["references"]) for r in data)
    s["monolingual_recordings"]=len(data)-s["mixed_recordings"]
    s["monolingual_seconds"]=sum(r["end"]-r["start"] for r in data if not r["references"])
    s["transcript_first_words_exact_target_script"]=kept
    s["transcript_first_words_exact_source_spelling_only"]=host
    s["transcript_first_words_other_or_missing"]=s["reference_changes"]-kept-host
    s["recall_at_half_second"]=s["within_half_second"]/s["reference_changes"]
    s["precision_at_half_second"]=s["within_half_second"]/s["confirmed_predictions"] if s["confirmed_predictions"] else None
    s["missed_switches_at_half_second"]=s["reference_changes"]-s["within_half_second"]
    s["unconfirmed_warnings"]=sum(r["unconfirmed_warnings"] for r in summary["per_clip"])
    (HERE/"scorecard.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(s,indent=2))

if __name__=="__main__":main()
