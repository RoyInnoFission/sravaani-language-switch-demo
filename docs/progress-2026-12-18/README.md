# Evidence behind the accuracy report

[Read the results in simple English](../ACCURACY-2026-12-18.md). These files contain aggregate historical local measurements. The ASR code tests were rerun for publication; the acoustic benchmarks were not rerun. See [verification.txt](../asr-workflow/verification.txt) for the latest 178-test output.

The combined `main` merge was also checked separately: [178 passing tests](main-merge-verification.txt). The microphone, player and conversation JavaScript passed `node --check`. No acoustic benchmark was rerun during merging.

| File | What it contains |
|---|---|
| [bengali-precision-scores.json](bengali-precision-scores.json) | Same-audio precision comparison on 300 clips, split into OpenSLR and DiarBench. |
| [bengali-experiment-scores.json](bengali-experiment-scores.json) | Optional multi-model comparison on 220 different clips. It is not the normal launcher's configuration. |
| [bengali-streaming-scores.json](bengali-streaming-scores.json) | Packet-streamed subset of 32 clips from the precision experiment. |
| [hindi-scores.json](hindi-scores.json) | 36-clip, 8-speaker precision comparison. |
| [english-scores.json](english-scores.json) | 32-clip Whisper final-pass comparison. |
| [lab-scores.json](lab-scores.json) | Small controlled speaker, interference and noise replay. |
| [conversation-endpoints.json](conversation-endpoints.json) | Three selected endings each from two continuous conversation samples. |
| [endpoint-rule-cases.json](endpoint-rule-cases.json) | 24 authored text inputs and the before/after waiting periods in milliseconds. These are policy cases, not recognition accuracy. |
| [enrollment-results.json](enrollment-results.json) | Latest 150-call verifier comparison, enrollment and reply counts. |
| [enrollment-stress.json](enrollment-stress.json) | Aggregate counts from additional wrong-enrollment stress controls. |
| [caller-previous-results.json](caller-previous-results.json) | Earlier verifier comparison; not pooled with the latest 150-call experiment. |
| [age-results.json](age-results.json) | Age model comparison on 60 recordings from 20 speakers. |
| [publication-evidence.json](publication-evidence.json) | SHA-256 hashes, local aggregate source locations and tested source commit. |

In recognition scores, `words` counts reference words, `wordErrors` counts substitutions plus deletions plus insertions, and `WER` is `100 * wordErrors / words`. `exact` counts complete normalized transcript matches. Character error excludes spaces. Different sets must not be pooled to claim one product accuracy. Bengali `exploratory95` bounds describe percentage-point WER reduction, not final WER.

In the lab scores, `lab0` and `lab1` are before and after. `guard` is the standard filter and `trial` includes optional extraction. `hits` and `mixed` count word matches ignoring order; they are not WER. `drafts` counts packets with draft words, which can repeat text. `background` counts final releases across six background-only controls. `pause` counts released turns for the two staged-gap inputs. The later final endpoint replay documented in the main report is separate from these lab0/lab1 counts.

In `enrollment-results.json`, `shared` uses the same 90 enrolled calls. Its arrays are `[before accepts, after accepts, trials, newly accepted, newly rejected]`. `own` arrays are `[before accepts, before trials, after accepts, after trials]`, using each model's enrolled cohort. `all` arrays use a common total including missed enrollment. `genuine` combines normal and brief replies; `other` combines wrong voices and agent-only speech. `play_` keys repeat decisions with simulated playback; they are not additional independent calls. `first_four` gives cumulative enrollment availability. `http` contains small live-worker integration counts as `[accepted, attempts]`. Do not interpret these arrays as word accuracy.

Original recordings, call text, incoming-line identifiers, individual voice embeddings and per-call tables are not included. The aggregate source paths in the manifest identify historical local outputs and are not download links. Independent reproduction requires the corresponding data, scripts and model versions. Public dataset credits and the limits of each sample are in the accuracy report.
