# Phase 5B streaming and isolation lab

Branch from Phase 5A commit 0560b2cd28139a12ac64823fddf76769a170812b.
Only the opt-in loopback laboratory creates a Phase 5B session. No lab
request can reach the dialogue API. A card marked final has no authority
to trigger healthcare actions. Keep production settings unchanged.

## Launch and human test

Use a **new tab** at http://127.0.0.1:18254/#microphone. A running lab
does not need another launcher. To start a stopped lab on the development
computer use PowerShell from the phase01 worktree.

~~~powershell
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --lab --port 18254 --open
~~~

The original page owns any existing take. Do not reload or close that tab.
A new tab cannot import its private JavaScript memory. Capture a fresh
consenting, fictional scenario. Choose the Phase 5B group in Experiment.
The default selector still permits the old Phase 4B and 5A controls.

1. Choose S, opt into memory replay, then record two separate natural
   requests with known clean speech, including one uninterrupted 3 s
   region. Allow a clear endpoint between them. Note actual speech times.
2. Include a short reply, another consenting speaker alone, simultaneous
   speech, a hesitation and a final appointment request. Stop. Use fictional
   names. Record independent words and actual end times where possible.
3. Replay R, then A through E. On A–E enter confirmed caller-only intervals
   for this exact take, e.g. 0-6,8-14 if those are the real boundaries.
   Allow VAD margins without including competitors. Live capture does not
   inherit trust. Interval confirmation is an offline diagnostic aid.
   Do not mark the first speaker by default. Repeat with a background-first
   opening and reverse the order after a cooldown.
4. Expand Live diagnostics and Decoder trace. Review the per-turn evidence,
   waveform ranges and exact rereads. A raw fallback is labeled
   matched_original. Note queue growth, clipped words and background words
   in drafts separately from those in finals. Save ratings before replay.
   The server stores only explicitly saved ratings under the ignored
   .local-demo/phase5b directory. Never publish ratings or transcripts.
5. Forget the take when done. Capture is bounded to 180 s. The existing
   30 s queue safety stop remains visible and cancels the run. A cancelled
   take is incomplete, never a benchmark success. Ctrl+C stops a foreground lab.

## Routing audit

The browser asks for one microphone channel with noise suppression, echo
cancellation and automatic gain disabled. Check the actual device settings.
The AudioWorklet uses the AudioContext sample rate and weighted integration
to emit 320-sample PCM16 blocks at 16 kHz. It checks offsets, final sample
count and flushes its tail. The main thread queues 2560 samples per HTTP
packet with a shorter final packet, followed by explicit finish. The saved
take contains these PCM blocks. No additional resampling on replay.

TurnStream keeps the original source alongside the delayed output. Raw PCM
drives speech regions, guard evidence and pause checks. A–E separately
reinspect raw samples in one ordered verifier worker, with a three-job
limit and a 2 s end drain. The decoder consumes the aligned routed PCM.
Before activation it is raw. After activation, span emissions, routing
crops, live captions and precision reads normally use extracted PCM.
A crop can span a transition or a buffered lead. Decoder events describe
the 16 kHz input intervals, total supplied samples including model padding,
turn, active state, elapsed time, reuse and fallback. Ranges exclude
artificial padding. A precision event covers the callable including
decoding. Speculative work can finish after its turn and carry the original
turn ID. Cancelled jobs and work finishing beyond the last poll may be absent.

R retains the existing strong caller restoration route in turn_routing.py.
An active, accepted caller_match with similarity >= .46, zero overlap,
no fixed prefix, observed voice, no playback and clean activity of at
least 600 ms can clear candidate caches and rerun recognition on the
original waveform. A later precision read can then use that original.
Earlier prepared reads belong to their captured input. The condition
does not prove that a particular competing word was restored. A–E have
no synchronous guard in TurnStream and cannot enter that restoration
branch. A raw observation in a pre-enrollment interval is expected.
A voice match alone cannot establish ownership of every decoded word.

## Experiments and contracts

All arms retain the pinned Phase 5A checkpoints, language rules, acoustic
preprocessing and Smart Turn settings. See [model inventory](phase5a.md).

| Arm | Difference |
|---|---|
| S | Common SraVaani, Silero, Smart Turn path with no isolation or identity |
| R | Phase 4B strict dual plus VoxLock, original enrollment and fallback |
| A | Phase 5A dual, always requested after a trusted continuous sample |
| B | A with one VoxLock intra-op thread instead of two |
| C | A with two streaming encoder threads instead of four and exact span reuse |
| D | B and C together |
| E | D with current-block risk assessment and guarded bypass |

F is withheld. Phase 5A single encoders lost genuine matches and native
VoxLock could not independently verify a caller. Legacy options remain
available under their original labels. No replacement or quantization.

VoxLock 1.3.1 uses its own three-second enrollment and int8 chunk network.
The public stream accepts arbitrary input pushes. It buffers for initial
256-sample reflection padding, runs 512-sample frames every 128 samples,
up to 100 frames per ONNX call and carries recurrent and overlap-add state.
Nominal lookahead is 384 samples at hop boundaries. Flush emits the withheld
tail. Streams initialize only on activation. No packet is skipped for low
energy. Digital zero counts exclude quiet nonzero packets. Skipping zero
input would change state. A push may buffer, run once or run multiple times.
The reported 484 was the sum of API pushes and flushes. For one stream
483 full packets would correspond to 77.28 s plus a flush. The historical
trace does not resolve packet sizes, actual ONNX executions or resets.

SraVaani shares one crop analysis between language and CTC. The existing
64-entry crop cache and span cache already avoid many repeats. Context
changes make overlapping windows distinct inputs. Live captions, pause
proposals, language checks, onset recovery and precision rereads can all
incur extra decoding. R can suppress drafts and gate final rereads.
C/D/E retain caption cadence and cache at most six additional exact span
outputs (16 MiB of scores) keyed by turn, clock, restoration state and
PCM. No approximate reuse across different audio. The lab collects completed streams before each switch and replaces
the streaming encoder under its single-owner lock only when the thread
count changes. Leaving the experiment restores the original settings.
The graph, optimization level and disabled worker spinning stay the same.
The main benchmark preloads both variants in one process. CTC and precision sessions remain unchanged.

E buffers four 160 ms packets before releasing the current audio to ASR
once a confirmed extraction sample exists. It can engage within a turn.
The entire triggering block is sent to extraction. Clean bypass requires
the existing frozen dual reference, solo evidence and the trained short
score on this very block. Conflicts, weak evidence, short tails and missing
anchors favor extraction. A running stream requires at least three active
blocks (1.92 s), two successive clean blocks and a between-turn transition
to release. Drain precedes raw bypass. A standalone tail <=256 samples
cannot start the native model and is retained raw. Block switching can
lose longer prior acoustic context. Pre-enrollment speech remains
provisional. Overlapping uncertain blocks veto E lab release. This
heuristic can still miss a competitor within a matching block.

Enrollment uses the frozen Phase 5A policy. Two distinct eligible trusted
turns must agree. No opening buffer item can verify itself. Rechecks
of the six most recent held turns remain review-only. A missing pair is
distinct from a missing VoxLock sample. In the reported human test,
71% and 47.4% exceed the .18 overlap screen. Either disqualifies that
opening as a clean anchor even if some speech was sufficient. 28.7%
coverage cannot satisfy the whole-turn rule. This occurs before pair
agreement. Only aligned listening could distinguish real overlap, a
segmentation error, extra speech within the turn or an interval error.
There is no evidence that the old run used stale probes.

## Measurement conventions

Live timing uses a monotonic browser clock and the input sample counter.
Capture drift and transport residual include browser scheduling. The
residual subtracts server processing from request round trip. It is not
a separate network measurement. The dashboard reports both the first
draft from detected onset and the age of the routed input at draft changes.
VAD-to-card time is distinct from the additional wait for a speaker update.
No timing here includes assistant response. The lab shows maximum queue,
recent history and the longest run above one packet. Counters include
gain/VAD, routing, extraction, speech checks and final status. Wall and
thread CPU counters overlap. Thread CPU excludes ONNX helper threads.
Process CPU uses 100% per logical core. See [paired results](phase5b-results.md).
