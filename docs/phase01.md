# Phase 1 · Audio preservation and VAD

**INCONCLUSIVE.** Keep the default inference path. Require independent manual validation before Phase 2. This branch is for local diagnosis only.

## Baseline and scope

GitHub HEAD was main at `428cfb8fd5d67ef17dd27de426c63111cacbcc28`. This is the rollback point and the source of the line numbers below. The worktree started there. The separate `improve/caller-continuity` head was `4919aaa3100b1640fb08dc8a643670ab23d30204`. No experimental speaker code was transplanted. The playback diff from main was empty for fix/segment-caller-evidence at ada6290. improve/recover-caller at d4415f1 also carries experimental segment and target gating.

```text
device → browser AEC + noise suppression → mono worklet → 16 kHz PCM16
       → queued POSTs (session, sequence) → Engine lock → TurnStream
worker → declared near track → per-stream sequence and call identity ↗
                        ├─ optional volatile copy in diagnostic dashboard only
                        ├─ input silence tracker and source → Silero → speech intervals
                        │                                     ├─ async speaker evidence
                        │                                     └─ pauses / turn endpoint
                        └─ original or trial VoxLock PCM → language crops → CTC spans
                                 → tentative evidence check → speaker decision
                                 → accepted final readings and events OR held reason
```

* `run_live_test.py:40–64` initializes the microphone-only page, strict trained caller matching, Hindi precision, English Whisper and language matching. `playback/live_decoder.py:20–40`, `sravaani.py:61–109` load SraVaani 1.0 (repository identification), streaming INT8 encoder verified selected here, CTC, SentencePiece, trilingual probe and context terms. The graph names alone do not independently attest the FastConformer release. Mel features use per-channel normalization. The decoder pads inputs below 512 samples. `playback/final_reading.py` uses CPU Whisper Base INT8 for English verification. `playback/bengali_final.py:24–74` loads the Bengali context and precision path. Smart Turn v3.2 supports endpoints. VANPY is ancillary age estimation, outside the replay.
* `playback/mic.js:648–674` requests mono, echo cancellation and noise suppression with AGC disabled. Browser/device processing may erase soft speech before server capture. Actual hardware settings and pre-DSP audio are unavailable. `playback/mic-worklet.js:4–48` averages fractional input widths, clamps to PCM range and flushes 320-sample blocks plus the final partial block. A fractional resampler remainder below one output sample is not emitted. `mic.js:7–8,146–169,473–500,586–618` batches 160 ms up to 3.84 s, retries once and stops above 45 s backlog. The 1 s fallback could close the port before a delayed stop acknowledgement. This race was reproduced in the simulated client. No claim about physical microphone frequency.
* `playback/live_server.py:119–210,222–231,273–308` serializes ownership and inference, caches one retry, rejects gaps and incomplete bodies, expires idle sessions at 90 s and limits reads to 15 s. Browser request timeouts are 60 s or 120 s for preparation. `voicebot_worker.py:31–40,173–221,273–318` is a separate route. It selects the declared near channel, uses a 10 s read and 5 s lock timeout, limits streams to 960000 bytes, 64 sessions and 90 s idle. Wrong layout or expiry can lose an entire input. No worker or gateway change.
* `playback/turn_routing.py:44–109,1039–1049,1079–1148` uses faster-whisper Silero v6 on source PCM. RMS gain targets .03 with a 20× cap and clipping only on the detector copy. The active custom logic uses 512 samples per frame, .38 onset, five consecutive frames below .16 for offset and strictly over 64 ms for an ordinary region. The weak fallback runs only when no firm region exists. Short isolated bursts or quiet speech beside loud speech can be missed. When inactive, only 960 ms remain for reconsideration. Fixed-language `playback/microphone_stream.py:19–43` is a different route with a 1.44 s idle tail. Do not infer live settings from generic VadOptions.
* `playback/turn_routing.py:326–351,413–457,525–605,623–672,1183–1234,1288–1306` uses 480 ms routing cells with 1.28 s crops, skips inactive runs, bounds refined evidence by the language cut and 125 ms context, and rolls long blocks at 30.24 s. Pause decisions can change as speech resumes. Weak-only regions with fewer than two raw tokens and insufficient endpoint evidence advance silently. Early speculative final jobs can be invalidated. Rejected text and silence are distinct from absent decoder input.
* `playback/speech_check.py:20–22,122–138,319–364,464–500,581–699` runs ECAPA, WeSpeaker ResNet34-LM, telephone verifier and pyannote segmentation 3.0. Probes need 800 ms voiced or a 125 ms pause plus 600 ms voiced before enrollment or 440 ms afterward. Many short clips cannot provide their own probe. Only completed evidence counts. Overlap, playback, interference, missing reference, uncertainty or pending work can block a turn even with a usable decode. Strict matching takes precedence over older README descriptions. `playback/caller_isolation.py:87–113` optionally delays or extracts PCM with VoxLock. The default guarded replay leaves isolation off.
* On caller-continuity, `run_live_test.py:95–154` selects additional modes and wideband fusion. `playback/target_speaker.py:182–244` can zero playback and consume unconfirmed windows. `playback/adaptive_caller.py:641–671` separates caption recovery from authorization. `playback/segment_gate.py`, `speaker_tracks.py`, `separate.py` and `assets/microphone-models.json` add segment gating, Sortformer and Libri3Mix assets. These are absent on main. No Sortformer or SepFormer inference or independent model-version validation here.

## What changed

Opt in before starting the automatic microphone. Worklet offsets and the end count guard capture continuity. A 10 s missing acknowledgement explicitly fails the recording instead of marking a potentially truncated reply complete. Ordered retries remain idempotent. A gap is rejected, not silently filled. A failure still requires repeating the reply.

The server lock protects a per-stream 40 s circular copy of incoming PCM16 (1.28 MB, sufficient for a 30.24 s block plus a maximum request and context). Half-open sample ranges distinguish provisional VAD, settled no-VAD, weak suppression, speaker status, verified or unguarded decisions and long-block decisions still pending. The last 256 intervals are retained and 24 displayed. Capacity rollover entries are not retroactively verified. Raw samples expire on overwrite or stream disposal. No audio export or replay to the assistant. The 240 ms review margin is clipped to available samples and only used to locate audio in memory. Uncertain speech stays subject to the original gates.

The dashboard counts unique refined CTC source samples, excluding separate routing crops, caption, Bengali retry and final verification passes. It shows the latest scored frame or unavailable for cached pauses. The comparison uses greedy CTC and processed wording for the latest kept turn only. It does not expose rejected words or perform a second live decode. Historical duration totals can exceed the ring length. The existing voice diagnostics remain available.

## Local Malda telephone experiment

Authorization was confirmed for local processing and aggregate reporting only. The original WAV files were read without modification. No raw files, paths, identifiers, recognized words or biometric vectors are included. Prior local materials include the FLEURS pilot, BanSpeech pause benchmark (VAD-selected), gold_eval, and the caller-continuity VAANI Malda public subset protocol. These do not supply independent labels for the authorized calls and were not pooled.

The selection algorithm ranks only immediate call directories by SHA-256 of a fixed prefix and the folder name. It takes the first 20 with matching clips. Within those folders it chooses up to five unused files nearest estimated PCM byte sizes 3500, 11500, 33000, 7000 and 24000, then orders by numeric clip index. This deliberately oversamples short clips. It is deterministic on an unchanged tree, not prevalence-weighted. Only selected WAVs were opened. Development and evaluation use the first and second ten calls. Caller IDs and independent speaker labels are unknown. Same-speaker crossover across calls cannot be ruled out.

| Split | Calls | Clips | <300 ms (subset) | <500 ms | 500–999 ms | ≥1 s | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 10 | 46 | 6 | 13 | 8 | 25 | 100.24 |
| Evaluation | 10 | 50 | 7 | 19 | 10 | 21 | 51.07 |

Mono PCM16 8 kHz was converted once per clip via polyphase 2× interpolation, rounding and saturating to PCM16. Every arm received the same converted input. There was no gain adjustment of the source or silence reconstruction. Each clip got a fresh audio stream, explicit stop, and no overlap with the previous clip. Separate caller identities persisted within each call for C and D, allowing the existing guard to decide who spoke. Fixed 160 ms packets with a short tail were paced by source sample clock and an empty finish followed. Actual browser batching, HTTP, AEC, device capture, UI rendering, age events, gateway and network are outside this replay. A and B are offline isolation controls, never delivered to the assistant. C and D run the existing guarded TurnStream including preview, FAQ context, language routing and normal final passes. C has diagnostics off and D has the retention ledger enabled. The full pipelines use additional final processing beyond the shared SraVaani decoder. Order alternates ABCD and BADC. D's browser stop handling is tested separately.

| Split / arm | Clips with text | <500 ms with text | p50 / p95 ms | Work RTF | Process CPU |
|---|---:|---:|---:|---:|---:|
| Dev A raw mixed SraVaani | 29 | 8 | 66 / 256 | .055 | 323% |
| Dev B Silero spans, mixed SraVaani | 25 | 2 | 59 / 256 | .043 | 314% |
| Dev C guarded baseline | 2 | 0 | 131 / 290 | .290 | 95% |
| Dev D guarded + ledger | 2 | 0 | 126 / 307 | .280 | 85% |
| Eval A | 39 | 12 | 60 / 95 | .063 | 345% |
| Eval B | 32 | 7 | 53 / 103 | .050 | 328% |
| Eval C | 3 | 0 | 122 / 287 | .229 | 76% |
| Eval D | 3 | 0 | 120 / 328 | .234 | 67% |

Latency for A/B is whole-clip processing. For C/D it is the delay from scheduled final audio sample to return of finish, including backlog, even for clips with no decision. It is not speech-end to first actionable text. Work RTF excludes pacing sleeps and setup. Process CPU includes waits and background jobs, with 100% per core. Single shared process peak working set 3361.7 MiB. Cold load, other local work, shared caches and job scheduling limit inference about speed. The complete run took 353.4 s including warmup. A first attempt failed early on an interval merge type mismatch, fixed before restarting on the same selection. Both attempts together were within 15 minutes. No parameter choice used evaluation outcomes.

On evaluation, B had no region in 11 clips. All 39 with regions excluded some leading samples and five excluded some trailing samples. These may be non-speech. B decoded 35.14 s. D registered 35.236 s settled VAD and 41.874 s unique refined CTC input. Across both splits D recovered all 96 converted inputs exactly, 989 packets in each guarded arm. No net missing or duplicated samples were found in D. This is an in-process invariant, not a measurement of hardware drops. Committed text matched between C and D on 96/96 including empty outputs. Each had 22 insufficient-evidence, 12 reference-required, 2 other-speaker and 1 pending hold on evaluation. These are turn counts. Dev showed one different rejection category across runs. Existing async speaker checks are timing sensitive. No guard or authorization relaxation is justified.

### Development grid

| Policy | Region seconds | Included clip edges out of 92 |
|---|---:|---:|
| Current .38/.16, 5 frames, >64 ms | 63.438 | 34 |
| >32 ms | 63.278 | 33 |
| .28/.12 | 65.486 | 33 |
| .50/.22 | 60.560 | 30 |
| 8 low frames | 64.558 | 34 |
| 3 low frames | 62.898 | 30 |
| ±64 ms | 68.526 | 37 |
| ±125 ms | 72.994 | 44 |
| ±240 ms | 78.526 | 59 |

Every policy found regions on 38/46 dev clips. The widest tested margin includes the most source edges and is used for review ranges only. More context may include another speaker. No evidence supports changing the live 125 ms decoder context or detector settings. All variants had zero positive samples on 32 s of synthetic controls (silence, white and modulated noise, hum, pulses). This does not estimate telephone false positives.

No gold transcripts or independent boundaries exist for this panel. WER, CER, deletion, insertion, substitution, genuine duration retention, misses, field false positives, first/last word and short-reply retention are unmeasured. Nonempty text can be wrong. Short clips can contain silence. The 99%/98% goals, clean WER, device latency and background safety remain unproven. D's evaluation p95 increased by 41 ms in this run. Do not promote it on this evidence.

## Reproduction and rollback

From this worktree in PowerShell, using the existing project packages under the sibling checkout and the ignored models link. Versions observed were Python 3.12, NumPy 2.5.5, SciPy 1.18.1, ONNX Runtime 1.32.0 and faster-whisper 1.2.1. See benchmarks/phase01-models.json for local SHA-256 pins, including optional files. No new model was acquired.

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONUTF8=1
$env:HF_HUB_OFFLINE=1
$env:OMP_NUM_THREADS=1
python -m unittest discover
node benchmarks/test_phase01.js
python -m benchmarks.phase01_noise
python run_live_test.py --port 18251 --open
```

Select Filter other voices and General question, open Technical diagnostics and enable before recording. Leave language detection enabled. Stop with Ctrl+C. For a behavioral rollback clear the checkbox and start a fresh session. For exact source rollback, stop the server, ensure the worktree is clean, then run `git switch --detach 428cfb8fd5d67ef17dd27de426c63111cacbcc28`. Relaunch on the same port. Return with `git switch optimize/phase-01-audio-retention`.

With an authorized local input directory in $root, run `python -m benchmarks.phase01 $root --manifest` to print anonymous selection rows, or `python -m benchmarks.phase01 $root --paced` for the full comparison. The watchdog exits at 895 s. Use `--split dev` for development. The held-out panel has been inspected and should not become tuning data. The aggregate report is benchmarks/phase01-results.json.

For supervised validation join anonymous call/order keys locally, mark language and switches, age group, gain, duration band, rural/urban noise, speaker changes, pauses, hesitation, overlap and interruptions. Obtain authorized independent caller and all-speaker intervals, word bounds, short-reply flags and transcripts including হ্যাঁ, না, ঠিক আছে, আচ্ছা, বলুন and শুনছি. Convert 8 kHz sample boundaries by multiplying by two. Use benchmarks/phase01_metrics.py with independently labeled half-open intervals and the appropriate stage mask. Score function inputs are caller, any_speech, words, short_reply and reference. Missing labels produce no corresponding score. Split connected calls and speakers together before calibration, then freeze and use fresh disjoint evaluation calls. Do not commit these annotations.

Baseline unittest discovery passed 250 tests. Final discovery passed 259. Node checked 16/44.1/48 kHz capture clocks, delayed drain and duplicate handling. Generated page and guarded Engine were smoke tested with 2560 synthetic silent samples. No physical microphone or human listening test was performed. Synthetic signal labels test software behavior only.
