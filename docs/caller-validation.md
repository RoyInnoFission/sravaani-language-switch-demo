# Caller recovery validation log

## Phase 1 · Reproduction

GitHub fix/segment-caller-evidence and the microphone checkout both pointed at
731b5d7361b15d2e13311f9d9f26b3446712e668. A separate worktree preserves ten
modified and three untracked files in the original checkout. The other remote
snapshot a15f294 omits the adaptive gate. The unmodified suite passed 319 tests.

The 30.9 s source was unavailable. Running benchmarks.provisional_case against
the archived gate reproduced four visible provisional turns, zero learned
examples and a final .365/.351/.357 comparison using synthetic embeddings
and assumed 55% activity. This satisfies the caption path but misses the 60%
learning floor. The reported cosine alone does not explain non-confirmation.
The baseline even reported 1.0 for an anchor just added. A short or unclean
span was separately classified short or uncertain.

## Phase 2 · Frozen controls

The launcher selects adaptive wideband filtering, first reply and segment gate,
with isolated caller audio and attributed ASR off. The telephone worker selects
trained fusion when adaptive mode is requested. No assumption of a separate
caller channel is safe from a mixed mono request. The model manifest is
assets/microphone-models.json. All files passed verify_microphone.py.
TurnModel uses 16 kHz PCM, Silero thresholds .38/.16, CPU ONNX and up to four
ASR threads. ECAPA (192) and WeSpeaker (256, 80-bin log mel, 25 ms/10 ms)
are individually normalized and scaled by sqrt(.4) and sqrt(.6). The browser
uses raw joint cosine, with no telephone centering. Wideband ordinary / strong
joint floors are .23/.31 below one second and .27/.36 otherwise, with independent
encoder checks. These are retained. An adaptive job expires in two seconds.
The opening probe is at most 1.5 s. Explicit gating happens before TurnStream
decodes. The original gate replaced failed ranges with silence and passed that
signal to both the decoder and SilenceTracker.

Pilot gates set before comparing outputs: fewer than 49 busy deletions,
at most 16 normal deletions, zero of 14 other clips admitted and gate RTF below
.35. Require no added word errors or blank clips in the paired language controls.
No production SLA or acceptable population leakage margin was supplied.
The 127-word English test uses two NOTSOFAR speakers with two enrollment clips
each, 14 target and 14 reciprocal non-target trials. Busy injects a single
failed admission on the first job of every clip. Neither busy nor normal
represents a complete browser call. All ASR metrics use minimum edit distance,
preferring fewer deletions on ties. CER excludes spaces.

VAANI Malda source: [cleaned subset](https://huggingface.co/datasets/abar-uwc/vaani-westbengal_malda-cleaned)
derived from [IISc–ARTPARK Project VAANI](https://huggingface.co/datasets/ARTPARK-IISc/Vaani).
The download script pins revision and SHA-256. An early run failed on the
unfinished second file. A second stopped on a Bengali-only assertion. Inspection
found 4,616 Bengali, 113 Hindi and 8 Marathi examples. Select Bengali first,
then take every 100th for forced Bengali CTC and every 400th for auto-language
streaming starting at zero. Each stream starts with no reference. Compare
identical clips with NFC normalization, preserving combining marks and deleting
punctuation from scoring. No explicit speaker field is present, so these are
ASR checks only. SLR104 Hindi uses every tenth case in the existing local panel.

## Phase 3 · Deferred verification

Original pipeline

```text
mic -> VAD -> speaker worker -> mask -> SilenceTracker + endpoint + ASR -> turn
```

Feature branch

```text
mic ─┬─> physical SilenceTracker
     └─> VAD -> indexed source PCM ─┬─> speaker worker -> retry / solo / overlap
                                   └─> optional private CTC
                 adjudication -> aligned decoder audio -> endpoint -> local text
                                                      -> verified_output -> actions
```

SegmentGate.feed, resolve and consume in playback/segment_gate.py retain
one immutable source candidate up to two seconds (64,000 PCM bytes). An
extra 500 ms of live backlog is tolerated before draining. A live busy or early
failed job can be retried once within 400 ms of original submission. The 2 s
worker expiry is unchanged. Empty buffers release the backing allocation.
A short candidate may get 300 ms of right context for VAD revision. Neither
adjacent identity nor adjacent speech is copied into a failed probe. A future
that is already running can outlive cancellation. Final unresolved audio is
still masked for the decoder. There is no indefinite or cross-turn PCM replay.
The existing optional AttributedASR path overlaps private decoding with speaker
checks via run_live_test.main --parallel-ctc. Normal and telephone settings
stay unchanged. This is not a fully asynchronous end-to-end decoder.
Thirty-seven gate, silence and retry tests passed.

## Phase 4 · Enrollment

playback/adaptive_caller.py changes AdaptiveGate.__init__, collect_extra,
finish_opening, quality, rank, model_scores, profile_support, corroborate_turns,
learn_reply, note_clean, caption_match, probe_solo, solo_candidate,
track_alternative and decision. The adaptive centroid pools ECAPA and
WeSpeaker separately with bounded quality weights on opening examples.
The immutable anchor still constrains every enrollment. Correcting secondary
cosine normalization required dividing the previous pooled thresholds by
sqrt(.6) to preserve the decision boundary. No production threshold was
relaxed. Scores are captured before insertion. Clean evidence excluded only
because of low activity can get a separate asynchronous solo crop. It must
pass both the original anchor and full-span consistency checks. It can
complete an acoustic profile, but permission is withheld until another reply.
In the synthetic .357 case the clean crop enabled readiness, the contaminated
crop did not, and neither authorized the turn. Without added evidence the
four-turn reconstruction remains provisional by design.

Up to three strong alternate candidates can veto blind microphone
confirmation after repeated disjoint evidence. The user must restart with
the intended caller alone. This is a conservative operator cue, not a trusted
identity selection protocol. The original opening may still be a bystander.
Sixty enrollment, retry and telephone tests passed. The disjoint-phrase
Kathbath opening check gave 74/82 genuine and 7/164 other provisional
matches in both versions versus 71/82 and 7/164 using a single sample.
No empirical improvement from weighting alone was established.

## Phase 5 · Overlap and endpoints

TurnStream.feed and pause_boundary in playback/turn_routing.py track physical
silence before masking. AdaptiveGate.revise_endpoint allows up to 333 ms for
an uncertain gap and only bridges to a separately matched caller. Smart Turn
and final ASR still consume caller-filtered audio. Separated and isolated
speech cannot train the trusted identity or authorize downstream actions.
Channel permutation and ambiguous winner tests passed. Fifty-five routing,
short reply, target, retry and silence tests passed.

On the synthetic Kathbath mixtures, rotating the caller produced 0/6
recovered three-way windows, 0/8 wrong outputs with caller absent. Independent
SepFormer diagnostics found five of six windows failed absolute score or
margin checks. The sole remaining candidate had 30% overlap and failed the
cleanliness gate. The best relative channels averaged +6.78 dB SI-SDR gain,
which did not yield verified word recovery. The two-second live budget is
too short for many windows. Do not deploy this overlap path as validated.

## Phase 6 · Comparative results

Each pair uses identical inputs. Timings are unpaced CPU replay on a shared
laptop. Runs are sensitive to scheduler load. The initial archive lacked
Smart Turn and scored 32/150 Bengali streaming errors. The matched rerun
with the checkpoint and assets restored supersedes that invalid comparison.

| Test | Words | Baseline WER → branch | Deletions | CER | Blank / missed clips |
|---|---:|---:|---:|---:|---:|
| English normal | 127 | 29.92% → 29.92% | 16 → 16 | 15.76% → 15.76% | 3 → 3 |
| English injected busy | 127 | 54.33% → 29.92% | 49 → 16 | 45.59% → 15.76% | 6 → 3 |
| Malda Bengali CTC, 47 clips | 592 | 23.99% → 23.99% | 18 → 18 | 9.86% → 9.86% | 0 → 0 |
| Malda Bengali streaming, 12 clips | 150 | 28.00% → 28.00% | 15 → 15 | 14.31% → 14.31% | 0 → 0 |
| SLR104 Hindi streaming, 10 clips | 114 | 42.11% → 42.11% | 2 → 2 | 46.24% → 46.24% | 0 → 0 |

The Malda samples overlap across protocols. The complete Bengali metadata
scan found 4,616 clips spanning 1.117–19.808 s. Only sampled clips were
transcribed. A descriptive clip bootstrap on streaming errors, 10,000 draws
with NumPy seed 8, gives 10.4–48.7% WER at the 2.5th and 97.5th percentiles.
The corpus lacks explicit speaker IDs and these are training-split examples.
Do not interpret this as a speaker-independent generalization estimate.
No English non-target clip passed in either condition (0/14). Exact short
responses changed from 0/3 to 1/3 under contention and remained 1/3 normally.
No worker timeouts occurred in those runs. Clip admission does not measure
downstream false acceptance.

In separate synthetic scenarios both versions dropped the same two-word
1.2 s caller phrase, including quiet, amplified, faster, reverberant,
noisy and echo variants, and the four-word returning phrase. A 650 ms
three-word reply passed both, with two word errors. The first brief fixture
was nonlexical and was replaced with a lexical example before scoring.
The long phrase retained 6,000 of 7,310 ms of clip support and had 4/21
word errors. Both held the two- and three-person mixed probes. Both suppressed
two other-speaker clips after enrollment. In a cold background-first test
both exposed a bystander preview and local caption once, with zero verified
outputs. Fresh identity per scenario prevents a spillover effect. Results
do not show reliable cold-start selection or continuity across a real call.

Exploratory score calibration used 2 development and 3 held-out NOTSOFAR
speakers with 40 development impostor comparisons. Zero development false
accepts were required for the 1% cap. Held-out pairs reuse speakers. These
are single-comparison counts, not the production two-anchor decision.

| Method | Wideband FA/68, FR/34, approximate EER | Band-limited FA/68, FR/34, approximate EER |
|---|---|---|
| ECAPA | 14, 5, 15.44% | 16, 8, 23.53% |
| WeSpeaker | 11, 4, 11.76% | 8, 4, 11.76% |
| Fixed fusion | 17, 3, 14.71% | 12, 4, 14.71% |
| Duration weighting | 19, 1, 11.76% | 12, 3, 11.76% |
| Activity weighting | 18, 1, 11.76% | 12, 4, 12.50% |
| Regularized logistic | 19, 1, 11.76% | 14, 3, 14.71% |

The simulated telephone condition uses 300–3400 Hz filtering and centering.
It is not a telephone network capture. None met the held-out constraint.
Production model files and weights are unchanged.

## Phase 7 · Runtime and regressions

SpeechChecks.inspect_async in playback/speech_check.py releases the permit
when executor submission fails. Live wideband admission no longer waits
150 ms on every new probe. Separator.__init__ in playback/separate.py turns
off idle ONNX thread spinning. No increase in worker count. All 53 focused
tests passed. Attributions and reference changes remain session-local.

| Replay | Baseline P50/P95/P99 ms | Branch P50/P95/P99 ms | RTF before → after |
|---|---|---|---|
| Busy English gate per clip | 658/2241/3071 | 795/1615/2051 | .186 → .163 |
| Normal English gate per clip | 1047/2290/2316 | 653/1587/1772 | .232 → .147 |
| Bengali streaming per packet | 8/427/1253 | 8/441/942 | .764 → .734 |
| Hindi streaming per packet | 10/368/850 | 11/425/805 | .658 → .746 |

The branch English process peaked at 1,968,025,600 bytes working set including
models. Gate CPU seconds for 121.06 s padded input were 22.32 → 21.42 busy
and 30.82 → 20.61 normal. The final separation run still recovered 0/6,
with P50/P95 of 2390/3353 ms compared to 2716/3578 ms before spinning was
disabled. Scheduling variance is large. The measurements do not establish
a speedup. Hindi RTF and both language P95 packet times worsened in the last
run. There is no paired RSS baseline or live speech-end-to-display percentile
study. Gate processing, packet time and end-to-final time are distinct.

## Phase 8 · Delivery and reproduction

playback/mic.js updates updateVoiceStatus, speakerFacts, turn details, status
labels and packet handling. AdaptiveGate.record_span and timing expose the
latest check without carrying scores across unscored decisions. Durations
refer to screened spans after opening, not human-labeled speech. Test coverage
is in test_retry_replay.py. The suite passed 331 tests. Node syntax, model
manifest verification, local /health and the dashboard response passed with
--checked --parallel-ctc. No physical microphone session was recorded.

From this isolated worktree in PowerShell, use the following. The existing
venv launcher points to a missing runtime. Python 3.12 with its package path
worked here. The extra data environment supplies PyArrow.

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONPATH+=";"+(Resolve-Path ../.venv-data/Lib/site-packages).Path
python verify_microphone.py
python run_live_test.py --checked --open --port 18279
```

Use http://127.0.0.1:18279/#microphone and select the guarded microphone.
Stop with Ctrl+C. Append --parallel-ctc for the experimental private pass.
Models and datasets are local and ignored. Another machine needs the pinned
model set plus the existing NOTSOFAR, Kathbath and SLR104 fixtures.

```powershell
python -m unittest discover -q
node --check playback/mic.js
python -m benchmarks.malda_download
python -m benchmarks.malda_eval --stride 100
python -m benchmarks.malda_eval --stream --stride 400
python -m benchmarks.malda_eval --hindi --stream --stride 10
python -m benchmarks.provisional_case
python -m benchmarks.retry_replay
python -m benchmarks.caller_scenarios
python -m benchmarks.fusion_ablation
python -m benchmarks.opening_profile
python -m benchmarks.overlap_validation
$env:COMPARE='libri3mix'
python -m benchmarks.separation_compare
```

For paired baseline runs, use the archived playback package with the same
assets. The following prepares a new local archive if needed. Run each
benchmark with the corresponding module name and flags in the last command.

```powershell
git archive --format=zip -o .local-demo/control.zip 731b5d7 playback assets
Expand-Archive .local-demo/control.zip .local-demo/control
New-Item -ItemType Directory .local-demo/control/models,.local-demo/control/.local-demo
Copy-Item models/smart-turn-v3.2-cpu.onnx .local-demo/control/models
Copy-Item .local-demo/libri3mix.onnx .local-demo/control/.local-demo
python -c "import sys;sys.path.insert(0,'.local-demo/control');from benchmarks.malda_eval import main;main()" --stream --stride 400
```

**Release decision: hold.** Pilot worker-contention and matched ASR checks
passed. Production acceptance remains unproven. Remaining gaps include a
consented original-session replay, real phone, whisper, distance and
code-switch controls, end-to-end speaker-attributed WER, corpus-wide
speech-time retention/leakage, reliable enrollment and provisional durations,
premature endpoint rates, a fully paired model-by-model ablation, and
statistical power for false acceptance. Mixed or unverified spans can still
be lost after the bounded deadline. No blind mono identity guarantee is possible.
