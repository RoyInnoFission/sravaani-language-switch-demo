# Phase 7B · Caller preservation laboratory

Experimental branch optimize/phase-07b-primary-speaker-preservation, based
on b932c8595b9217a20ada5f13eb3da09739f64507. Read [measured results](phase7b-results.md)
alongside the [Phase 7A signal-path audit](phase7a.md).
The original G, H3, authorization paths and production defaults are retained.
The lab does not perform appointments, advice, dialogue delivery or other actions.

## Launch locally

If already running, open [the local laboratory](http://127.0.0.1:18254/#microphone)
in a fresh tab. Keep any older page holding an in-memory recording open.
Audio in an old tab cannot be inferred from its identifier or migrated by
starting a new server. For a cold start on the development machine, run
PowerShell from the directory containing phase01.

~~~powershell
Set-Location .\phase01
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --preservation --port 18254 --open
~~~

Wait for Ready. Use Ctrl+C to stop a foreground instance. Use --integrated
alone for Phase 7A or --endpoint alone for Phase 6B. Only one active
microphone session is supported per server. Use fictional content and
consented participants. The loopback server has no patient file browser.

## First human comparison

1. Choose **I0**. Select a guided Bengali prompt and the matching reply
   type. Enable retention. Speak two natural solo answers, with a pause
   after each. Include at least four seconds of uninterrupted speech in
   the first. Wait for a clear handover between answers.
2. Have a consenting second speaker talk or play permitted Bengali video
   audio through a loudspeaker. Speak over it, pause for three seconds while
   it continues, then resume. Leave four seconds of final silence. Stop
   and wait for the queue to drain. Keep the first take short.
3. Listen from the cursor. Mark intended caller ends before their trailing
   silence. Enter the actual two clean intervals in seconds on replay,
   for example 0-5, 8-12 only if those intervals are clean. Do not include
   competing words. The initial unmarked capture is provisional raw audio.
4. Replay **I0** first with the confirmed intervals. Check activation and
   both anchors. Alternate original and extracted playback at the same
   position. Compare I1 then I2 with the same settings. I4 repeats the
   conservative confirmed route. Save local ratings before switching.
5. For each unwanted card, compare both tracks at its sample range. Record
   audible background words, missing caller words, a recognition error,
   a false or late boundary, or processing delay separately. Check empty
   events too. If unsure, leave the cause unassigned. A fresh read can
   disagree because of segmentation or decoder context.
6. Try **I3** with no role information and again simulating two prompted
   replies. Use a clean opening exchange and a separate adversarial take
   starting with another voice. Do not mark mixed intervals as clean.
   Confirmed fallback on replay is a separate comparison.
7. Under competition, try the short-answer guide, date and doctor repairs,
   fictional grouped digits with a correction, an unfinished clause, two
   related symptoms and a local Bengali/English request. Use the automatic
   context mode with a fictional preceding question. Replay with matching
   manual context, an intentionally wrong dialogue slot and unknown context.
   Keep the actual audio and markers unchanged. Each take uses one context.

The manual guide, observed boundary marks and rating tags cannot enter G.
Only the chosen context and designated enrollment information enter decisions.
The automatic mode uses supplied dialogue state first, then a conservative
keyword match on the preceding assistant prompt. Multiple candidate slots
or no recognized slot fall back to an open reply. The caller's draft cannot
supply its own preceding question. This is a local simulation with no live
assistant integration. The question field is omitted from saved ratings.

## Architecture

~~~mermaid
flowchart TD
  X[Raw PCM · 16 kHz sample clock] --> P[Opening words held from first packet]
  X --> M[Operator-confirmed prior intervals]
  X --> U[I3 first two separate automatic turns]
  U --> V[Clean tiles · Pyannote · ECAPA · WeSpeaker · trained consistency]
  V --> R[Guided candidate or unresolved role]
  M --> B[Session bank]
  R --> B
  B --> E[Continuous 3 s VoxLock reference if eligible]
  X --> Y[Aligned raw until activation then persistent VoxLock]
  E --> Y
  Y --> S[Silero speech activity]
  S --> T[I2 and I3 optional trailing activity check]
  X --> T
  B --> T
  T --> G[Hybrid G · pause draft · Smart Turn]
  S --> G
  Q[Manual or prior dialogue context] --> G
  Y --> A[SraVaani streaming and precision reads]
  G --> A
  B --> C[Raw speaker probe coverage]
  X --> C
  A --> F[I1 through I4 residual review]
  C --> F
  Y --> F
  F --> D[Separate extracted check and conditional fresh reread]
  D --> H[Review only · retain original words and sample ranges]
  F --> H
  P --> H
  A --> H
~~~

### Decisions and limitations

* I0 calls the unmodified H3 processing path. All variants use existing
  model assets, thresholds, precision recognition and the G policy.
  VoxLock state persists until the final flush. Original and emitted
  samples remain aligned, with no raw substitution for an extracted reread.
* I1 uses half-open sample spans ending at G boundaries. It reports
  post-routing Silero duration, energy change, available cached CTC
  tail margin, normalized draft/final agreement and speaker coverage.
  A low margin below 1.5 plus disagreement raises a review flag. It is
  not calibrated recognition confidence. An unavailable margin stays unknown.
  A provisional card goes to the quarantine review category only if all
  raw speech tiles are eligible nonmatches and their aligned extracted
  tiles also qualify as nonmatches. Both channels share the same source
  and are correlated. A short, quiet or partially covered turn alone
  cannot meet this rule. For quarantined spans up to ten seconds a
  fresh isolated read checks repeatability. Its words never replace the
  original. An empty event is always retained.
* I2 additionally looks at consecutive 960 ms raw and emitted windows.
  Both need at least 600 ms Silero support, clean verification evidence
  and dual nonmatches on two successive windows after a prior match or
  overlap indication. Only trailing VAD support can be shortened. Keep
  at least 800 ms of prior span, preserve resumed regions beyond the
  checked range and leave both waveforms untouched. The trailing hypothesis
  is reevaluated at each completed window. This conservative rule may miss
  low-level residuals. A trigger is not proof the competing voice was alone.
* I3 adds natural opening analysis. Use the first two completed automatic
  turns only. Require a clean continuous three-second first sample,
  qualifying tiles of at least 650 ms covering at least 45% of estimated
  speech, existing Pyannote eligibility and trained agreement. An extra
  WeSpeaker cosine floor of .20 is a development hypothesis alongside
  the existing ECAPA and enrollment tests. The second answer must agree
  with both the first candidate and the actual reference. Failure,
  ambiguity or an unprompted recurring voice leaves the role unresolved.
  No subsequent third turn can silently replace a failed opening. A
  guided candidate may start extraction only on later audio. A repeated
  helper could still answer both prompts. No authenticated role is proved.
* I4 retains confirmed enrollment and the I1 acoustic path. Its more
  conservative review priority requires at least two distinct emitted
  VAD regions of 440 ms or longer on an otherwise quarantined card.
  This post-hoc rule is calculated on the same scalar evidence in the
  dashboard and the report. It does not modify recognition. Multiple
  bursts in one recording are correlated. This is a development safeguard
  against a single short mixed burst receiving undue priority.

Every card remains held. Quarantine is a review classification, not
deletion or approval. No source switches are made in response to weak
recognition. Discard ends the session's reference ownership. Local
ratings under .local-demo/phase7b may contain sensitive text. Keep
these files private and never add them to source control.


## Reproduce locally

Use the same offline environment as above, the local reviewed development
selection and the original pinned assets. Stop the microphone server
before running heavy replays on a memory-limited computer. Set $root to
the authorized input directory. Keep the console logs private.

~~~powershell
$env:SRAVAANI_CALLER_FUSION = 'trained'
$env:SRAVAANI_REQUIRE_CALLER_MATCH = 'on'
python -m benchmarks.phase7b $root
python -m benchmarks.phase7b_report
python -m benchmarks.phase7b_context $root
python -m unittest discover
node benchmarks/test_phase01.js
node --check playback/preservation_ui.js
~~~

The benchmark uses the lab's held-only path with dual speaker evidence.
It disables automatic delivery and English fallback for every arm. It
saves local measurements after each session. Verify 20 completed runs.
If the 1000 s soft limit intervenes, use --resume only on the identical
code, models, review manifest and data. Running without $root on the
context command exercises only scripted G policy fixtures. Review
recordings, ratings and local traces must stay outside version control.
