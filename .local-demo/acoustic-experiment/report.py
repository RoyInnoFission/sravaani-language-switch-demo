"""Write a readable paired result from the locked test and score files."""
from compare import HERE, read, verify

def main():
    refs=verify()
    systems=read("comparison.json")
    systems["secondary"]=read("secondary-comparison.json")
    names=["Current demo","Acoustic, conservative","Acoustic, best development F1"]
    metrics=[r["summary"] for r in systems.values()]
    s=metrics[0]
    mixed=[r for r in refs if r["references"]]
    n=s["reference_switches"]
    included={r["speaker"] for r in mixed}
    assert all({r["clip"] for r in score["recordings"]}=={r["id"] for r in refs} for score in systems.values())
    lines=["# Hindi and Bengali switch detection on held-out Kathbath speakers","",
        f'{s["mixed"]} original, single-reader recordings contain {n} annotated changes. The {s["controls"]} separate controls from the same readers total {s["control_seconds"]:.2f} seconds. Each detector received the same WAV and the same initial language.',
        "", "| Metric | "+" | ".join(names)+" |","|---|---:|---:|---:|"]
    def row(title,fn):lines.append("| "+title+" | "+" | ".join(str(fn(m)) for m in metrics)+" |")
    row("Predicted switches across all clips",lambda m:m["predicted_switches"])
    row("Correct direction within ±0.50 s",lambda m:f'{m["within_half_second"]}/{n}')
    row("Recall",lambda m:f'{m["recall"]:.1%}')
    row("Precision",lambda m:"undefined" if m["precision"] is None else f'{m["precision"]:.1%}')
    row("F1",lambda m:f'{m["f1"]:.1%}')
    row("Unmatched predictions at ±0.50 s",lambda m:m["unmatched_predictions_at_half_second"])
    row("False switches on controls",lambda m:m["mono_false_switches"])
    row("Mixed-clip predictions with no same-direction reference within 2 s",lambda m:m["mixed_spurious_2s"])
    row("Quote entries timed correctly",lambda m:f'{m["correct_entry_boundaries"]}/{m["mixed"]}')
    row("Returns timed correctly",lambda m:f'{m["correct_return_boundaries"]}/{m["quotes_with_return"]}')
    row("Both entry and return timed correctly",lambda m:f'{m["correct_both_boundaries"]}/{m["quotes_with_return"]}')
    row("Quote opening words missed in target script",lambda m:f'{m["missed_exact_entry_words"]}/{m["mixed"]}')
    row("First words missed at all boundaries in full transcript, target script",lambda m:f'{n-m["exact_entry_words"]-m["exact_return_words"]}/{n}')
    row("Correct first word starting a correctly timed new-language span",lambda m:f'{m["exact_words_at_timely_switch"]}/{n}')
    all_checks=[[k for r in sc["recordings"] for k in r["checks"]] for sc in systems.values()]
    for title,criterion in [
            ("First word aligned only in the original host-script spelling",lambda k:k["source_spelling_only"]),
            ("First word aligned to a different spelling or word",lambda k:k["aligned_word"] is not None and not (k["source_spelling_only"] or k["exact_in_transcript"])),
            ("First word aligned to a deletion",lambda k:k["aligned_word"] is None)]:
        cells=[str(sum(criterion(k) for k in checks)) for checks in all_checks]
        lines.append("| "+title+" | "+" | ".join(cells)+" |")
    lines+=["","## What happened on these recordings","",
        "On speaker 188, the sensitive classifier switched to Hindi at 1.680 s (reference 1.622 s) and returned to Bengali at 3.600 s (reference 3.522 s). SraVaani wrote दिल वाले as two words. The exact-word scorer aligned वाले to the single reference word दिलवाले and counted a mismatch. On speaker 219 the classifier also timed both switches, but the word alignment marked the returning Bengali word গানে as missing.",
        "",
        "The conservative classifier's single hit was the whole-slogan onset मोदी at 5.280 s (reference 5.302 s). All of the sensitive classifier's timely switches occurred in Bengali-host recordings. Every system missed both ends of the 0.740 s Bengali insertion একলা চলো in the only Hindi-host recording. The sensitive classifier's two control false switches occurred in the same Bengali recording. It also added an unrelated pair early in speaker 1174's mixed recording.",
        "","## Each reference boundary","",
        "The target word and reference time come from the corpus transcript and independent acoustic alignment. Each system cell gives its nearest same-direction event within 2 s and the aligned word in its complete transcript. A dash means the event or word was absent. Times are seconds from file start. JSON also contains the full list of unmatched predictions and the first word of each routed span.",
        "","| Speaker | Direction | Reference time | First word | "+" | ".join(names)+" |","|---|---|---:|---|---|---|---|"]
    members=[{r["clip"]:r for r in score["recordings"]} for score in systems.values()]
    for c in mixed:
        for j,r in enumerate(c["references"]):
            cells=[]
            for score in members:
                k=score[c["id"]]["checks"][j]
                t=k["predicted_s"]
                cells.append(("—" if t is None else f"{t:.3f}")+" / "+(k["aligned_word"] or "—"))
            lines.append(f'| {c["speaker"]} | {r["from"]} → {r["to"]} | {r["at"]:.3f} | {r["accepted"][0]} | '+" | ".join(cells)+" |")
    lines+=["","## Data and scoring","",
        "AI4Bharat Kathbath supplies the speaker IDs, recordings and source transcripts. The mixed clips are read sentences containing quoted phrases, titles or slogans. A switch begins at the first word of the full quote, including a shared noun or proper name where applicable. Returning to the sentence language adds a second reference when the quote ends before the recording. Ordinary names and loanwords outside the annotated phrases are treated as part of the host language. These are hand-selected examples of short phrases. They do not establish spontaneous call-center performance.",
        "",
        "The complete and shortened romanizations were force-aligned independently of either detector with the same MMS alignment model. These are estimated acoustic onsets rather than human-timed gold annotations. Maximum full/short onset disagreement was "+f'{max(abs(r["at"]-r["alternate_at"]) for c in mixed for r in c["references"]):.3f} s. Agreement between the two alignment contexts cannot rule out systematic timestamp error.',
        "",
        "A timing hit requires matching direction and at most 0.50 s of absolute error, one-to-one within each file. An unmatched prediction at this tolerance may be real but mistimed. Controls have no labelled Hindi–Bengali change. Word retention uses a normalized utterance-level word alignment with prespecified acceptable spellings in the new language’s script. A host-script rendition can preserve sound while failing this metric. Correct routing additionally requires the expected word at the start of the predicted span. Metrics measure offline boundary location, not streaming confirmation delay.",
        "",
        "The frozen SraVaani encoder generated 2,048 features by pooling the central and full portions of 1.28 s crops, spaced 240 ms apart. A logistic-regression head trained on 600 voiced windows in each language (150 monolingual recordings, 30 speakers). The model uses an energy mask and a two-state Viterbi decoder. Existing SraVaani language-constrained recognition transcribes the resulting spans. Both acoustic settings use the same fitted weights. The default transition cost of 20 prioritized fewer false switches on development controls; a secondary cost of 4 maximized development F1. Both choices preceded inspection of held-out predictions.",
        "",
        "For a quote surrounded by the host language, the conservative path must pay two switch penalties, totalling 40. Each active 240 ms cell contributes at most 5 in favour of the other language. Even perfect scores therefore require at least eight active cells (1.92 s worth of grid evidence) to break even. A boundary can still be placed early or late if nearby cells favour the quote. This constraint makes the conservative setting a poor fit for a one- or two-word insertion. The same calculation with cost 4 requires two active cells. A quote that ends with the file needs only one transition.",
        "",
        "Development used 30 further monolingual recordings from six other speakers and the 12 clips from the preceding four-reader test. All evaluated speakers and recording IDs were excluded from both fitting and development. “Fresh” applies to this experiment; the base model’s pretraining exposure is unknown. Speaker 481 utters a phrase also heard from a different reader in the previous benchmark.",
        "",
        "Two sensitivity checks below drop the two whole-slogan entries that start on shared vocabulary (speakers 278 and 1174), or the reader of the previously heard phrase (481). Each column is a correct-direction hit count out of the remaining references.",
        "", "| Sensitivity | "+" | ".join(names)+" |","|---|---:|---:|---:|"]
    for title,excluded in [("Exclude shared-word slogan entries",{"278","1174"}),("Exclude repeated phrase",{"481"})]:
        cells=[]
        for score in systems.values():
            checks=[k for r in score["recordings"] if r["speaker"] not in excluded for k in r["checks"]]
            cells.append(f'{sum(k["within_half_second"] for k in checks)}/{len(checks)}')
        lines.append("| "+title+" | "+" | ".join(cells)+" |")
    if "934" not in included:
        lines+=["","A seventh reader (934) was reserved before training. Their audio could not be verified in the available sources in time for this run. Only the six verified readers enter the denominators."]
    lines+=["","[Original corpus and downloads](https://github.com/AI4Bharat/IndicSUPERB) · [Vistaar evaluation audio](https://github.com/AI4Bharat/vistaar) · [Kathbath mirror](https://modelscope.cn/datasets/ai4bharat/Kathbath)",
        "","## Local replay","","From the language-change-detector project in PowerShell:","",
        "```powershell",r".\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\compare.py",
        r".\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\secondary.py",
        r".\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\report.py","```",
        "","The raw outputs are baseline.json, acoustic.json and secondary.json. The score files are comparison.json and secondary-comparison.json. references.json has the input hashes, source IDs, expected words and reference times. fit.json and secondary-lock.json record the development decisions and weight hashes."]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("Results written",len(refs),"recordings")

if __name__=="__main__":main()
