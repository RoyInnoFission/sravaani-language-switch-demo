# Public gold-reference streaming evaluation

This evaluates the existing application, without training or tuning on the test predictions. Read [the frozen protocol](PROTOCOL.md) before interpreting results. Original waveforms, complete reference text and per-speaker prediction traces stay in the ignored `.local-demo/gold-eval-2026-12-18` directory.

Sources:

- [Microsoft NOTSOFAR](https://huggingface.co/datasets/microsoft/NOTSOFAR), published evaluation audio and ground truth, CC BY 4.0. [Annotation definitions](https://www.chimechallenge.org/challenges/chime8/task2/data).
- [OpenSLR 104 / MUCS 2021](https://www.openslr.org/104/), published blind-test Bengali–English and Hindi–English speech and transcripts, CC BY-SA 4.0.
- [DEMAND](https://zenodo.org/records/1227121), living-room, cafeteria and traffic noise, CC BY 4.0.

From the repository root, using the existing Python virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r benchmarks/gold_eval/requirements.txt
.venv\Scripts\python.exe benchmarks/gold_eval/acquire.py selection
.venv\Scripts\python.exe benchmarks/gold_eval/acquire.py notsofar
.venv\Scripts\python.exe benchmarks/gold_eval/acquire.py slr
.venv\Scripts\python.exe benchmarks/gold_eval/acquire.py noise
.venv\Scripts\python.exe benchmarks/gold_eval/prepare.py
.venv\Scripts\python.exe benchmarks/gold_eval/prepare_slr.py
.venv\Scripts\python.exe benchmarks/gold_eval/validate.py
.venv\Scripts\python.exe benchmarks/gold_eval/audit.py
.venv\Scripts\python.exe benchmarks/gold_eval/run.py freeze
.venv\Scripts\python.exe benchmarks/gold_eval/run.py direct
.venv\Scripts\python.exe benchmarks/gold_eval/run.py caller
.venv\Scripts\python.exe benchmarks/gold_eval/run.py isolation
.venv\Scripts\python.exe benchmarks/gold_eval/run.py latency
.venv\Scripts\python.exe benchmarks/gold_eval/run.py multilingual
.venv\Scripts\python.exe benchmarks/gold_eval/score.py
.venv\Scripts\python.exe benchmarks/gold_eval/verify_downloads.py
.venv\Scripts\python.exe benchmarks/gold_eval/provenance.py
.venv\Scripts\python.exe benchmarks/gold_eval/http_smoke.py
.venv\Scripts\python.exe -m unittest discover *> .local-demo/gold-eval-2026-12-18/unit-tests.log
.venv\Scripts\python.exe benchmarks/gold_eval/report.py
```

Network downloads require connectivity and several GB of free space. The four NOTSOFAR meetings are a fixed panel, not the complete official challenge. The expanded local audit found older NOTSOFAR experiments, with no selected meeting ID in those manifests; this is a new-recording panel from a previously used corpus, not a new corpus or a verified unseen-speaker panel. OpenSLR 104 has no source-name match in the audited records and is the primary fresh recognition corpus. Upstream model pretraining exposure remains unknown. The multilingual segments contain technical vocabulary and language mixing.

Keep this dated evaluation directory attached to its frozen runtime. Do not overwrite its freeze and reuse old result files after changing models or code; use a separate evaluation directory for a new runtime. Resuming Direct/multilingual skips completed files and is intended only for the same frozen run.

The runner uses the production `TurnStream`, live caption, speaker guard, final decoder and `AsrEvents` components. It does not automate a browser, microphone device, telephone gateway, connected bot, intent receiver or actual speaker playback. Caller/latency arms are replayed at original speed; bulk recognition is unpaced and its processing factor is not response latency. Gold speaker aliases designate corpus speakers, not authenticated caller identities. No gold labels are supplied to the recognizer.

The scorer includes empty outputs as deletions and allows WER above 100%. Human transcription and speaker annotations provide independent references; automatic age estimates, loudspeaker state and semantic turn-ending intent are not gold-labelled here. Any results for those fields must remain unverified.

`http_smoke.py` adds one isolated real HTTP/SSE integration check using a temporary loopback server and a fresh session ID. It never reuses the user's running microphone session. This check is separate from accuracy scoring and does not test the browser or physical microphone. See [the audit and scoring supplement](SUPPLEMENT.md) for the expanded prior-use audit and benchmark-only scoring dependency.
