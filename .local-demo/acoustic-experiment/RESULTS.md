# Hindi and Bengali switch detection on held-out Kathbath speakers

6 original, single-reader recordings contain 10 annotated changes. The 12 separate controls from the same readers total 68.62 seconds. Each detector received the same WAV and the same initial language.

| Metric | Current demo | Acoustic, conservative | Acoustic, best development F1 |
|---|---:|---:|---:|
| Predicted switches across all clips | 2 | 1 | 10 |
| Correct direction within ±0.50 s | 0/10 | 1/10 | 6/10 |
| Recall | 0.0% | 10.0% | 60.0% |
| Precision | 0.0% | 100.0% | 60.0% |
| F1 | 0.0% | 18.2% | 60.0% |
| Unmatched predictions at ±0.50 s | 2 | 0 | 4 |
| False switches on controls | 0 | 0 | 2 |
| Mixed-clip predictions with no same-direction reference within 2 s | 0 | 0 | 2 |
| Quote entries timed correctly | 0/6 | 1/6 | 4/6 |
| Returns timed correctly | 0/4 | 0/4 | 2/4 |
| Both entry and return timed correctly | 0/4 | 0/4 | 2/4 |
| Quote opening words missed in target script | 5/6 | 5/6 | 5/6 |
| First words missed at all boundaries in full transcript, target script | 5/10 | 5/10 | 6/10 |
| Correct first word starting a correctly timed new-language span | 0/10 | 1/10 | 2/10 |
| First word aligned only in the original host-script spelling | 3 | 4 | 1 |
| First word aligned to a different spelling or word | 2 | 1 | 4 |
| First word aligned to a deletion | 0 | 0 | 1 |

## What happened on these recordings

On speaker 188, the sensitive classifier switched to Hindi at 1.680 s (reference 1.622 s) and returned to Bengali at 3.600 s (reference 3.522 s). SraVaani wrote दिल वाले as two words. The exact-word scorer aligned वाले to the single reference word दिलवाले and counted a mismatch. On speaker 219 the classifier also timed both switches, but the word alignment marked the returning Bengali word গানে as missing.

The conservative classifier's single hit was the whole-slogan onset मोदी at 5.280 s (reference 5.302 s). All of the sensitive classifier's timely switches occurred in Bengali-host recordings. Every system missed both ends of the 0.740 s Bengali insertion একলা চলো in the only Hindi-host recording. The sensitive classifier's two control false switches occurred in the same Bengali recording. It also added an unrelated pair early in speaker 1174's mixed recording.

## Each reference boundary

The target word and reference time come from the corpus transcript and independent acoustic alignment. Each system cell gives its nearest same-direction event within 2 s and the aligned word in its complete transcript. A dash means the event or word was absent. Times are seconds from file start. JSON also contains the full list of unmatched predictions and the first word of each routed span.

| Speaker | Direction | Reference time | First word | Current demo | Acoustic, conservative | Acoustic, best development F1 |
|---|---|---:|---|---|---|---|
| 219 | bn → hi | 1.282 | पहला | 0.000 / पहला | — / পহেলা | 1.680 / সমলা |
| 219 | hi → bn | 2.762 | গানে | 2.190 / গানে | — / গানে | 2.880 / — |
| 188 | bn → hi | 1.622 | दिलवाले | — / দিলওয়ালে | — / দিলওয়ালে | 1.680 / वाले |
| 188 | hi → bn | 3.522 | সিনেমা | — / সিনেমা | — / সিনেমা | 3.600 / সিনেমা |
| 1174 | bn → hi | 4.262 | चौकीदार | — / চৌকিদার | — / চৌকিদার | 4.560 / इधर |
| 278 | bn → hi | 5.302 | मोदी | — / মোদী | 5.280 / मोदी | 5.280 / मोदी |
| 481 | hi → bn | 1.602 | একলা | — / एकला | — / एकला | — / एकला |
| 481 | bn → hi | 2.342 | का | — / का | — / का | — / का |
| 502 | bn → hi | 2.822 | सोने | — / সনে | — / সনে | — / সনে |
| 502 | hi → bn | 3.702 | ছবিতে | — / ছবিতে | — / ছবিতে | — / ছবিতে |

## Data and scoring

AI4Bharat Kathbath supplies the speaker IDs, recordings and source transcripts. The mixed clips are read sentences containing quoted phrases, titles or slogans. A switch begins at the first word of the full quote, including a shared noun or proper name where applicable. Returning to the sentence language adds a second reference when the quote ends before the recording. Ordinary names and loanwords outside the annotated phrases are treated as part of the host language. These are hand-selected examples of short phrases. They do not establish spontaneous call-center performance.

The complete and shortened romanizations were force-aligned independently of either detector with the same MMS alignment model. These are estimated acoustic onsets rather than human-timed gold annotations. Maximum full/short onset disagreement was 0.000 s. Agreement between the two alignment contexts cannot rule out systematic timestamp error.

A timing hit requires matching direction and at most 0.50 s of absolute error, one-to-one within each file. An unmatched prediction at this tolerance may be real but mistimed. Controls have no labelled Hindi–Bengali change. Word retention uses a normalized utterance-level word alignment with prespecified acceptable spellings in the new language’s script. A host-script rendition can preserve sound while failing this metric. Correct routing additionally requires the expected word at the start of the predicted span. Metrics measure offline boundary location, not streaming confirmation delay.

The frozen SraVaani encoder generated 2,048 features by pooling the central and full portions of 1.28 s crops, spaced 240 ms apart. A logistic-regression head trained on 600 voiced windows in each language (150 monolingual recordings, 30 speakers). The model uses an energy mask and a two-state Viterbi decoder. Existing SraVaani language-constrained recognition transcribes the resulting spans. Both acoustic settings use the same fitted weights. The default transition cost of 20 prioritized fewer false switches on development controls; a secondary cost of 4 maximized development F1. Both choices preceded inspection of held-out predictions.

For a quote surrounded by the host language, the conservative path must pay two switch penalties, totalling 40. Each active 240 ms cell contributes at most 5 in favour of the other language. Even perfect scores therefore require at least eight active cells (1.92 s worth of grid evidence) to break even. A boundary can still be placed early or late if nearby cells favour the quote. This constraint makes the conservative setting a poor fit for a one- or two-word insertion. The same calculation with cost 4 requires two active cells. A quote that ends with the file needs only one transition.

Development used 30 further monolingual recordings from six other speakers and the 12 clips from the preceding four-reader test. All evaluated speakers and recording IDs were excluded from both fitting and development. “Fresh” applies to this experiment; the base model’s pretraining exposure is unknown. Speaker 481 utters a phrase also heard from a different reader in the previous benchmark.

Two sensitivity checks below drop the two whole-slogan entries that start on shared vocabulary (speakers 278 and 1174), or the reader of the previously heard phrase (481). Each column is a correct-direction hit count out of the remaining references.

| Sensitivity | Current demo | Acoustic, conservative | Acoustic, best development F1 |
|---|---:|---:|---:|
| Exclude shared-word slogan entries | 0/8 | 0/8 | 4/8 |
| Exclude repeated phrase | 0/8 | 1/8 | 6/8 |

A seventh reader (934) was reserved before training. Their audio could not be verified in the available sources in time for this run. Only the six verified readers enter the denominators.

[Original corpus and downloads](https://github.com/AI4Bharat/IndicSUPERB) · [Vistaar evaluation audio](https://github.com/AI4Bharat/vistaar) · [Kathbath mirror](https://modelscope.cn/datasets/ai4bharat/Kathbath)

## Local replay

From the language-change-detector project in PowerShell:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\compare.py
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\secondary.py
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\acoustic-experiment\report.py
```

The raw outputs are baseline.json, acoustic.json and secondary.json. The score files are comparison.json and secondary-comparison.json. references.json has the input hashes, source IDs, expected words and reference times. fit.json and secondary-lock.json record the development decisions and weight hashes.
