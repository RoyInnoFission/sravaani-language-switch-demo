# Phase 2A · Verification scheduling and held drafts

This is a local, shadow-only experiment based on `7e33fe748f80cf588865fbdd5fa982acc8d7535d`. The normal TurnStream has no before_verification implementation. Only the benchmark subclass implements the callback. No change to the deployed worker, UI, models, speaker score thresholds, language routing, or endpoint policy is required. The benchmark does not invoke an assistant. Keep individual review data and numerical outputs in ignored local storage.

## Failure model

1. At each observed turn the stock scheduler in playback/speech_check.py, SpeakerGuard.observe, computes actual VAD support in a contiguous window up to three seconds. It schedules at 800 ms voiced, or after a 125 ms pause at 600 ms before enrollment and 440 ms with a reference. Paused probes use genuine context on each side. An abrupt end does not automatically constitute this pause. Probe scheduling differs from the 650 ms clean evidence requirement for trained enrollment.
2. SpeechChecks.inspect_async uses one nonblocking worker slot. An occupied slot yields busy. A submitted job is pending until both embeddings and segmentation finish. Early ECAPA alone does not meet telephone fusion requirements. The stock decision collects available work without waiting. A pending result at that boundary is not a timed-out job.
3. The historical review trace records only final decisions with a turn key. Suppress-preview calls also invoke identity scoring, and are excluded. Phase 1B did not record every rejected submission or the exact time each late job finished. Whole-clip offline voiced duration alone cannot establish that an individual turn had a schedulable window. A fresh instrumented replay is used to distinguish those cases.
4. Even completed probes require sufficient clean enrollment evidence, agreement between independent examples, and a qualifying probe. Overlap, interference and unverified speaker rejection remain in force.

## Intervention

The hook runs after tentative speech screening and before interference checks. It sees only the bounded closing turn and real sample indices. The baseline only observes. Numeric budgets enable a single end-of-stream submission when there was no previous submission, there is no pending or complete evidence, playback is absent and the applicable paused-probe minimum is met. Zero enables the new submission with no blocking. There is no synthetic tail, duplicated packet, gap removal, extension into another reply or change to any score threshold.

At closure a positive budget allows one bounded wait for the outstanding job before the original decision path. A wait deadline counts a still-incomplete job at that instant. The normal guard may still collect a result before its final decision or use another completed window. The budget is per turn, not per file. A busy slot is recorded separately. No cancellation, shared mutable callback into a later session or automatic acceptance is added. Results are observational. Work completion varies with CPU scheduling, and even two zero-wait runs can differ.

## Privacy and delayed reconsideration

playback/verification_shadow.py holds drafts only in RAM with a per-call owner token, chronological clip ordinal, half-open 16 kHz sample timestamps, monotonic age, and bounded contiguous audio. Default limits are eight drafts per call, 90 s eligibility, 4096 characters and three seconds of PCM each. Expiry is checked on access and all entries are cleared at session end. The benchmark considers only missing reference, insufficient evidence and pending verification holds with at least 440 ms of VAD support. It excludes playback, explicit overlap and identity mismatches. Buffers are lock protected and consume candidates once. No raw words, vectors or audio are serialized.

For this retrospective check only, the last chronologically qualifying, listener-confirmed pair is used when its second member arrives. A draft cannot be one of its own anchors or come from a later clip. Rescoring uses fresh fixed identities, the original interference and speaker guard and enrollment disabled. Only counts of attempts and matches are returned. Nothing can be sent or redelivered to an assistant. A match would still require fresh user confirmation before acting on any delayed request.

## Protocol

All source clips come from the original ten development calls. The human-review manifest is locally bound to the reviewed audio. Reviewed patient labels are required for both anchors. Both must be at least one second long, contain at least 650 ms of voiced support, and pass the Phase 1B clean-probe screen, unchanged ECAPA and telephone enrollment checks. For each eligible group the first chronological qualifying pair is frozen. Remaining reviewed patient clips are disjoint probes. This is a reference-conditioned diagnostic; some probes may precede a reference in source time. Different-speaker trials require explicit independent review of the exact pair and probe. Different group IDs alone confer no label.

* Reviewed arm — apply baseline and 0/100/200/300/500 ms to identical confirmed targets and controls. Every trial has a fresh, fixed reference. Controls are not independent population estimates when they share a reference.
* Natural arm — replay the entire development panel with automatic enrollment per call, using stock scheduling and the prespecified maximum 500 ms stress condition. The same chronological selection and input are used in both. Counting verified output is separate from enrollment. Short means less than 1 s total source duration. Without independent word and interval references, short text availability cannot establish semantic correctness or word retention.
* Missing-probe arm — replay only the historical 23 clips with identical empty initial identities across all budgets. None started with a confirmed reference. Removing provisional history isolates scheduling. This arm is not an enrollment or caller accuracy benchmark.

Pacing uses 160 ms packets, a partial tail and explicit empty finish. Clips retain their own sample origin. No removed sections are recreated. Median and 95th percentiles use linear interpolation. End-to-end latency starts at the scheduled first sample and ends at return of finish, including the recording. Finish delay subtracts the source duration, including any accumulated backlog. CPU is process CPU time divided by elapsed wall time with 100% per core, including pacing waits. No network, browser, microphone or assistant work is included. Each completed decision needs a full collected probe. Multiple probes in a turn count once. Counts at close, timeouts and final decisions are separate measurements.

## Reproduction on the authorized machine

Use the unchanged Phase 1 model pins and local environment. Set $root to the private input directory. Both experiments require the original local Phase 1B trace and the completed review manifest. The second uses the remaining allowance recorded by the first.

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONUTF8=1
$env:HF_HUB_OFFLINE=1
$env:OMP_NUM_THREADS=1
python -m benchmarks.phase2a $root
python -m benchmarks.phase2a_missing $root
python -m unittest discover
```

Outputs are .local-demo/phase2a/summary.json and missing.json. None denotes baseline. Numeric keys are wait milliseconds. Only completed sections are checkpointed. Inspect the section count and the exit code. The experiments are capped below 15 minutes, including reserve. Do not mix partial runs. For source rollback stop the experiment and, from a clean worktree, run `git switch --detach 7e33fe748f80cf588865fbdd5fa982acc8d7535d`. Return with `git switch optimize/phase-02a-verification-scheduling`.

## Interpretation limits

The replay is sequential. Load, cache state and asynchronous completion vary across trials. Read deadline counts together with process utilization and latency. An early ECAPA-only result can change a hold reason without a full telephone probe. Absence of a busy observation is not historical evidence of an always-idle worker. The small reviewed cohort and repeated reference pairs do not establish a population false-acceptance rate. This branch makes no default scheduling recommendation beyond preserving the current behavior pending stronger evidence.
