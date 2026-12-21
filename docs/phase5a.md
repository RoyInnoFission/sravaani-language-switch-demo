# Phase 5A speaker ablation lab

This branch starts at Phase 4B (5f1d8df). It leaves the production route, earlier
experiments and dialogue authorization unchanged. Only the loopback lab can run
these variations. A final lab card has no authority to trigger an assistant.

## Use the lab

From the ASR worktree in PowerShell, with the same offline packages as Phase 4B, run

~~~powershell
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --lab --port 18254 --open
~~~

Open http://127.0.0.1:18254/#microphone in a **new tab**. An older page
owns its own in-memory take. Reloading it loses the take. This lab does not
export audio or transfer it between tabs. Use only consenting speakers and
fictional requests. Keep the original tab open if you still need it.

1. Select Reference (Phase 4B F with VoxLock), allow memory replay and start.
   Make a natural request with at least three uninterrupted seconds of clean
   voice. Pause for an endpoint, then make another clean request. Note times.
   Add secondary speech, speak over it, stop while it continues, then ask a
   new question, hesitate and give short replies. Stop capture. Keep within
   180 seconds. Record times and rate each turn before changing runs.
2. Choose A. Mark **only** the two known caller-only intervals on that saved
   take, in seconds, e.g. 0-6,8-14. Cover the VAD margins while excluding
   background voice. Replay. Reuse those intervals for B through F. For
   custom variants choose the encoder and isolation controls and read the
   effective plan. Use the same context, device and take throughout.
3. Repeat on separate background-first and overlap-first takes. Leave the
   opening unmarked. Live A–F capture never inherits prior confirmation.
   Without confirmed intervals the experimental arms remain provisional.
4. Expand turn details for sample ranges, both reference cosines and skips.
   Monitor the activation count. A requested extractor can remain idle.
   Check missed words, background words, early/late cuts, latency and queue
   growth separately for provisional and final text. Save ratings before
   replay. Forget the take after comparison. Ratings with optional text stay
   in ignored .local-demo/phase5a/observations.jsonl (legacy runs in phase4b).
   Do not publish these files. Ctrl+C stops a foreground server.

## What the audit found

Phase 1 and 1B showed how much text can be lost before a reference exists.
Phase 2A separated scheduling from authorization. Phase 2B found strong
duration and preprocessing dependence. Phase 3A showed why automatic
opening enrollment is unsafe. The Phase 4A/B endpoint, resampling and
language paths remain in place. See the corresponding reports in docs.

In playback/speech_check.py the guard starts around 800 ms, with pause
opportunities after 125 ms (600/440 ms evidence rules), rolling up to 3 s
and a roughly 1 s stride or earlier pause probe. Busy workers, short clips
and early results can leave portions untested. CallerIdentity can select the
strongest evidence and corroboration need not cover every segment. A new
pair can influence the same decision that established it. In live_lab.py
the last displayed probe need not be the winning one. A retained latest
status is display state. It does not prove a stale decision authorized the
reported background turn. Other possible causes include contaminated
anchors, a local match inside a long changing turn or high similarity.
The 133.12 s observation lacks aligned probe traces and independent speaker
boundaries. No particular cause or rate can be assigned from that report.

The original caller_isolation.py combines corroborated samples from two
banks (at least 1.6 s total), repeating if needed for 3 s. TurnStream can
decode the original again on strong evidence. Verification can still see
the raw source. The strict path can reject before final recognition.
The new variants keep provisional decoding independent of speaker success.

## Components and scheduling

Exact hashes are in benchmarks/phase01-models.json. Sizes in bytes on this
machine follow. The local dependencies were Python 3.12.10, NumPy 2.5.5,
SciPy 1.18.1, ONNX Runtime 1.32.0 CPU, SentencePiece 0.2.3, faster-whisper
1.2.1 and voxlock 1.3.1.

| Component | Checkpoint and size | Work |
|---|---|---|
| SraVaani 1.0 | stream-int8/encoder.onnx 2359736 + data 636678144, ctc-sravaani.onnx 20504839, tokenizer.model 325287 | Shared streaming encoder and CTC, up to four threads |
| Precision reread | encoder-sravaani.onnx 1772880090 | Existing language-dependent final path |
| English option | whisper-base/model.bin 145217532 | Existing int8 English final checks, three threads, never a reference generator |
| Silero v6 | silero_vad_v6.onnx 1245151 | Streaming regions and an additional raw-turn pass |
| Smart Turn 3.2 | smart-turn-v3.2-cpu.onnx 8679182 | Pause candidates, two threads |
| ECAPA-TDNN | ecapa_tdnn.onnx 83404680 | 192-D spectral voice features, primary identity and agreement |
| WeSpeaker | voxceleb_resnet34_LM.onnx 26530309 | Independent 256-D embedding |
| pyannote 3.0 | sherpa-onnx-pyannote-segmentation-3-0/model.onnx 5992913 | Powerset speaker slots and overlap, no caller identity |
| Dual calibration | telephone_mean.npy 1920, telephone_verifier.npz 3216764 | Telephone centering, enrollment and reply scores |
| VoxLock | revision 2413b292bc2c337bfc19a9802aaf3e011e68e9c4, enroll.onnx 21023799 and chunk_int8.onnx 56560589 | Native 48000-sample enrollment, two threads, stateful extraction |

VoxLock builds its own representation. Neither external embedding replaces
it. A uses both encoders, B only ECAPA, C only WeSpeaker. D/E use B/C
verification with extraction requested after earlier conflict or overlap,
cleared after a full match. This cannot protect the first surprise intruder.
F uses only native extraction with the common ASR stack, no pyannote or
identity model. It requires human-confirmed clean speech and holds all
output. No unverified first-speaker heuristic is used.

Verifier sessions initialize only selected models (one thread each).
VoxLock loads at a turn boundary once an eligible contiguous 3 s sample
exists and activation is requested. No repetition, padding or reference
splicing. A stream persists while active and flushes delayed samples on
switch or finish. A maximum of three jobs share one ordered worker per
session, with a two-second total final drain. Missing, late and wrong-turn
results hold. A 32 s raw ring fails closed on overflow. For each endpoint,
tile raw VAD bursts into balanced disjoint windows up to 2 s. Skip tentative
or sub-440 ms windows. An accepted window needs usable solo activity,
voice fraction at least .45, overlap below .18 and confirmed overlap below
.08. Coverage counts qualifying windows over raw VAD samples, not true
speaker occupancy. All windows must match the prior frozen reference.
Times use the original 16 kHz sample clock. Age measures the gap from
the probe end to the endpoint. Worker time includes queueing.

Two different confirmed clean turns supply the longest eligible window
(at least 650 ms each). Agreement freezes the pair for that session.
The last six opening turns can reuse cached vectors for retrospective
review excluding both anchors. No retrospective change can release a
request. Only scalar cards remain for ratings after finish.

A uses the original centered, normalized sqrt(.4)/sqrt(.6) fusion,
raw ECAPA agreement at least .20 and trained enrollment minimum 1.21.
Reply minima are 3.12 under 1.5 s and 1.43 otherwise. B–E use separate
raw cosine screens strictly above the maximum of ten reviewed development
negative pairs for **both** anchors (ECAPA 0.458971, WeSpeaker 0.428599,
rounded here). Without the private Phase 2B extended file these paths
hold. These exploratory screens reuse controls and have no independent
operating-point validation. They cannot support production decisions.
No neural weights, quantization, production thresholds or endpoint rules
changed. See [measurements](phase5a-results.md).
