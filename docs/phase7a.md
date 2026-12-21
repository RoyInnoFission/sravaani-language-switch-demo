# Phase 7A · Primary speaker and conversational endpoints

Experimental branch optimize/phase-07a-speaker-endpoint-integration based on
2c7e3054db3d54dd58cda2e5fd4ab04dc0d980c0. Read the
[paired results and limitations](phase7a-results.md) before using H0–H4.
There is no assistant connection or production change. The previous G lab
remains available with --endpoint. No enrollment phrase, new model,
denoiser, retraining or change to the existing verification thresholds.

## Local lab

Use the existing Windows development environment from the workspace parent
of phase01. If the server is already running, open a fresh tab at
[the 7A lab](http://127.0.0.1:18254/#microphone). An old tab retains its
own audio in browser memory. Its take cannot transfer to this lab.

~~~powershell
Set-Location .\phase01
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --integrated --port 18254 --open
~~~

For a foreground server use Ctrl+C to stop. Use a different free port if
the old lab is still running. The server binds loopback, serves the microphone
page, worklet, health and model status, and accepts only owner-bound sessions
for streaming and rating. No file chooser, patient library or embedding route.
Only use fictional microphone material with everyone's permission. Saved
ratings can include private words. Keep .local-demo/phase7a local.

## Compact microphone review

1. Start with H0. Choose the Phase 6B guide and set the preceding question's
   expected reply. Enable consent for retention. Use two distinct ordinary
   solo replies with a clear pause between them. Include at least four seconds
   of uninterrupted speech in the first. Leave an extra pause before the test.
2. Try an isolated reply, then the same speaker with a nearby helper or a
   Bengali video on a loudspeaker. Stop talking for three seconds while the
   other voice continues, resume, then leave four seconds of silence.
   Mark the intended ends of caller speech. Leave internal hesitations unmarked.
3. Listen to the recording and enter two disjoint confirmed solo intervals
   for replay, for example 0-5, 8-12 only if those are the actual times.
   Never include the competing speaker. Keep intervals, audio and expected
   context fixed while replaying H1 through H4. Save ratings before each replay.
   Wait for the queue to drain. Compare Original microphone with VoxLock output
   from the same cursor. Extracted playback starts no earlier than activation.
   The red H4 bars mark blocks withheld from G. The audio selector plays the
   pre-veto extractor signal so the reason for loss can be investigated.
4. Repeat the six brief answers in confirmation context under competition.
   Then use date/time context for a correction while another person speaks.
   Compare a helper, television speech and two simultaneous helpers separately.
   Mark recognition errors, missing caller words, background words, wrong
   rejection and incorrect timing separately. Check even empty events.
5. On a fresh take let the helper speak first or begin together. Leave intervals
   blank. Confirm that the first words remain provisional and no recurring
   voice receives the caller role automatically. Try later designated solo
   intervals on replay. Earlier words stay held. No retrospective authorization.

The five prior human G recordings (12 intended replies, 12 reported successful
boundaries, no empty events) motivate these checks. They are development
observations. They were neither imported nor recreated.

## Signal and authorization paths

~~~mermaid
flowchart TD
  IN[16 kHz PCM16 · session clock] --> R[Raw buffer]
  R --> RV[Raw Silero activity]
  R --> B[Designated earlier solo intervals]
  R --> U[Unassigned recurring voice candidates]
  U --> HOLD[Local review only]
  B --> P[Pyannote solo and overlap checks]
  P --> K[Clean continuous 48000 samples]
  P --> A[Two disjoint consistent dual anchors]
  K --> V[VoxLock persistent stream]
  R --> V
  V --> Y[Aligned output + flush]
  Y --> EV[Extracted Silero activity]
  R --> G0[H0 / H1 raw G]
  R --> G2[H2 raw G shadow and cut clock]
  G2 --> C[Cut aligned extracted interval]
  Y --> C
  C --> D[H2 isolated reread]
  Y --> G3[H3 extracted G]
  R --> W[H4 bounded raw block checks]
  A --> W
  Y --> W
  W --> G4[H4 attributed extraction into G]
  G0 --> REVIEW[Provisional cards]
  D --> REVIEW
  G3 --> REVIEW
  G4 --> REVIEW
  REVIEW --> T[H1–H4 raw turn tiles]
  R --> T
  T --> S[Pyannote + ECAPA + WeSpeaker + telephone fusion]
  A --> S
  S --> HOLD
  REVIEW --> HOLD
~~~

### Architecture audit

* [Phase 1](phase01.md) and [1B](phase1b.md) isolated the gap between raw
  transcription availability and strict output. [2A](phase2a.md) separated
  scheduling, evidence and provisional recovery. [2B](phase2b.md) showed
  reference and duration sensitivity. These results argue for measuring
  activity, words, speaker presence and delivery separately.
* [3A](phase3a.md) tested the original VoxLock stream. Native enrollment
  identifies an acoustic source without resolving its role. [4A](phase4a-results.md)
  showed losses under the complete guard. [4B](phase4b.md) introduced guided
  replay. [5A](phase5a-results.md) showed that a matching mixture can pass
  speaker checks and that neither encoder alone was reliable. [5B](phase5b-results.md)
  traced potential raw restoration. [6A](phase6a-results.md) and
  [6B](phase6b-results.md) showed that separation and continuation conflict.
* In the original strict path, [TurnStream.feed](../playback/turn_routing.py)
  counts arriving samples and computes silence on raw input. When extraction
  runs it retains raw source_pcm while accumulating emitted audio in pcm.
  For the emitted interval [base,base+n), Silero and same_pause use the
  aligned **raw** source. The detector applies bounded RMS gain, uses
  512-sample frames and may use 32 frames of prior context across rollover.
  Raw background can therefore supply a later edge, new onset or pause reset.
* Streaming crops, caption, CTC spans and pause drafts use pcm, normally
  extracted when active. Smart Turn uses at most eight seconds ending
  125 ms beyond the last eligible VAD edge, starting no earlier than 125 ms
  before the first edge. Thus strict mode can combine raw timing and
  extracted acoustic evidence. The cached draft and context feed G in the
  experimental path. G by itself has no speaker identity.
* Bengali precision can use up to two seconds before the first region and
  800 ms after the last, bounded by available PCM. Early reads can take
  125 ms of real right context plus padding. The original strict
  matched_original branch can switch to raw before candidates and final
  rereads when the guard reports a clean match, score at least .46, zero
  overlap and at least 60% caller activity without other/overlap evidence.
  An embedding match does not certify every frame. This is a possible
  contamination route. The historical YouTube incident lacks causal proof.
* [SpeakerGuard](../playback/speech_check.py) probes up to three seconds
  ending at a raw VAD edge, optionally padding brief pauses by 50 ms left
  and 62.5 ms right. It checks voiced support, worker availability and
  progression. Pyannote can select dominant solo runs before both encoders.
  Slot errors, short coverage, asynchronous completion and partial matches
  affect the identity decision. [CallerReference](../playback/caller_isolation.py)
  can join corroborated samples and repeat short evidence to three seconds.
  The original failure path can return pending raw samples.
* H0–H4 use the [Phase 6B Session](../playback/endpoint_lab.py) without
  installing the strict speaker_guard or caller_audio hooks. The [integrated
  wrapper](../playback/integrated.py) supplies the selected waveform before
  G sees it. All normal rereads stay on that path. Raw diagnostics and
  voice checks cannot overwrite decoder PCM. H2 deliberately retains
  a private raw timing decoder, including its own drafts and precision work.
  Its output after activation is suppressed and the aligned extracted
  interval is read by a fresh session without shared raw recognition caches.
  This changes decoding context and cost. H2 is a boundary-triggered reread
  experiment, not a fully streaming isolated captioner.


## What the integrated laboratory actually tests

| Arm | Timing, VAD, pause draft and Smart Turn | Displayed recognition | Role evidence |
| --- | --- | --- | --- |
| H0 | Raw G | Raw G | None |
| H1 | Raw G | Raw G | Dual checks on raw turns |
| H2 | Raw G on the emitted clock | Aligned VoxLock reread after activation | Dual checks on raw turns |
| H3 | VoxLock G | VoxLock G | Dual checks on raw turns |
| H4 | Attributed VoxLock G | Same attributed stream | Raw block checks plus raw turn checks |

Until activation, all paths preserve raw speech provisionally. A recurring
unassigned cluster can be observed from earlier natural turns. It cannot
select a role. The live microphone supplies no authenticated track. H1–H4
use operator-confirmed earlier intervals only on replay. This is assisted
enrollment. G markers and ratings have no access to the decision path.

The [reference bank](../playback/integrated.py) considers each designated
interval once after it has arrived. Split VAD regions into balanced tiles
of at most two seconds. Discard tentative or sub-650 ms enrollment tiles.
The existing 5A criteria require less than 18% hard overlap, less than 8%
confirmed overlap, at least 45% speech and 45% solo coverage without
slot extraction. Take the longest eligible tile per interval. Two disjoint
consistent observations freeze the dual anchors using the existing .20
ECAPA consistency floor and trained enrollment check. No rolling update,
self-verification, repeated reference audio or stale replay delivery.
An independently confirmed continuous 3 s clean window can seed VoxLock
before a second anchor. This is separate from verifying identity. The UI
shows these states independently. The bank trusts the operator's assignment,
which can be wrong. Unconfirmed background-first and mixed-first speech
cannot seed VoxLock.

Activation occurs between turns on the next eligible packet. Unchanged
VoxLock v2 INT8 streaming state persists through subsequent activity.
Use cumulative emitted samples rather than a constant sample shift.
The 24 ms context and chunk cadence delay output. H2 waits for the same
raw interval to become available on the output clock. G receives at most
2560 samples per call. Smaller releases can change its VAD grid and
draft timing. H4 holds up to a 20480-sample block plus extractor delay.
A single final flush must balance every sample. Invalid lengths, nonfinite
output and missing tails fail explicitly. The lab never fills missing audio
with raw microphone samples.

H4 compares raw Silero regions, extracted activity and a raw dual probe per
1.28 s block. A clean scored nonmatch replaces the block with equal-length
zeros only on the G path. Uncertain or overlapping evidence retains
extraction. A matching but attenuated block is flagged and cannot restore
raw speech. This is a bounded attribution test. Adjacent decisions are
independent and cannot guarantee a maximum turn length. A brief target
inside a nonmatching block can be lost. The extracted playback remains
available before that veto. The activity bands are rolling two-second
Silero estimates. The bottom timeline is G's selected activity and cuts.

Full-turn checks use [Phase 5A Evidence](../playback/ablation.py) on raw
intervals from the prior boundary to the current one. They require full
eligible VAD coverage, the existing 440 ms probe minimum, both encoders,
Pyannote and the unchanged brief/normal trained telephone thresholds.
Reference intervals cannot provide independent matches. Scores indicate
presence only. All cards including H0 are held for local inspection.
There is deliberately no automatic purity approval, even after a match.
The test cannot measure production false authorization under this policy.

## Reproduce

Stop other model servers before timing. Use the environment above, the
authorized input folder in $root and the existing local review manifests.

~~~powershell
python -m benchmarks.phase7a $root
python -m benchmarks.phase7a_report
python -m benchmarks.phase7a_controls $root
python -m unittest discover
node benchmarks/test_phase01.js
node --check playback/integrated_ui.js
~~~

The main run checkpoints completed sessions in .local-demo/phase7a/result.json
and has an 895 s watchdog. Use only complete comparisons. The report prints
aggregate values. The separate sensitivity diagnostic reuses the same
development sources. Private measurement files include sample positions and
are excluded from version control. No unlabeled recognition serves as truth.
