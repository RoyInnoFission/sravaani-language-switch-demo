# Phase 4A • private minimal ASR evaluation

This offline experiment starts at 46a3e6a3587b208c4bb48ed0f65c3e91c6542da1.
It has no assistant, booking, server or delivery interface. Production stays unchanged.
Use the measured [aggregate report](phase4a-results.md) with the limitations below.

## Reproduction

Use the existing offline Phase 3A Python environment from the repository root with
the private development review files and local checkpoints. Set $root privately.
Do not redirect private predictions or microphone output to shared logs.

~~~powershell
$env:PYTHONUTF8='1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:SRAVAANI_CALLER_FUSION='trained'
$env:SRAVAANI_REQUIRE_CALLER_MATCH='on'
python -m benchmarks.phase4a_review $root
python -m benchmarks.phase4a $root
python -m benchmarks.phase4a_report
python -m unittest discover
node benchmarks/test_phase01.js
~~~

The fixed ten-call development selection revalidates 46 candidate files against local
reviews. It never advances into evaluation calls. Only reviewed patient clips enter
inference. Each call starts a fresh guarded identity, advancing in chronological order.
Missing conversation is left missing. Independent human comparisons supply the other
voice probes after the guard hears each pair of reference clips. It may fail to enroll.
Probe counts describe text exposure under these conditions, including repeated sources.
They cannot estimate biometric false acceptance.

Only the private file .local-demo/phase4a/private.json holds provisional hypotheses
by anonymous recording key and configuration. Preserve the separate unfiltered A
reading even when C or E is empty. No automatic promotion or replay into actions.
Protect this directory like the original data. Never send it to a remote service.
Rerunning replaces private predictions. An 850 s watchdog limits execution.
The aggregate generator accepts complete results only and emits no free text.

## Models and input

The [asset manifest](../benchmarks/phase01-models.json) pins files by SHA-256.
The benchmark checks all included ASR assets and the installed Silero model.
Python 3.12.10, ONNX Runtime 1.32.0 CPU, NumPy 2.5.5, SciPy 1.18.1,
faster-whisper 1.2.1, CTranslate2 4.9.2 and SentencePiece 0.2.3 were installed.

- All arms share SraVaani 1.0, prepared stream-int8/encoder.onnx with external
  weights, ctc-sravaani.onnx, tokenizer.model and the existing context-term spotter.
  Input is the original 8 kHz mono PCM16, converted with the Phase 1 polyphase
  resampler to 16 kHz. No reconstructed pauses.
- A uses mixed-script whole-clip decoding. B uses the same decoder independently
  on Silero VAD v6 spans. Existing adaptive gain applies to VAD only. Thresholds
  are 0.38 and 0.16 with a five-frame hangover and existing weak evidence rules.
  P is an extra B diagnostic with 125 ms real context on each side and merged
  overlapping intervals. A/B/P require the complete recording here.
- C uses TurnStream with FAQ context, browser preview computation, 160 ms packets,
  existing adaptive rules and Pipecat Smart Turn v3.2 CPU ONNX revision
  f766f81d3cfdf7737ac64aad813d91bbfd56bf93. R is the same adaptive policy with
  Smart Turn absent and unpaced replay. Its counts have no latency interpretation.
  An offline fixed 600 ms silence comparator counts B gaps including real final
  silence. Opportunities and emitted turns measure different things.
- C/D/E/R retain the existing Hindi/Bengali/English acoustic probe, automatic
  routing, SraVaani full precision encoder-sravaani.onnx for eligible precision
  rereads, bn-context.npz and optional local Whisper base INT8 English final
  pass. This production path can differ from mixed batch decoding. Compare C/E
  to isolate guard effects more closely. Shared CPU pools and caching can affect timing.
- D adds only a causal fourth-order Butterworth high-pass at 180 Hz, with
  per-recording state retained across packets. It tests low-frequency suppression
  before VAD and ASR. SciPy was available locally. No extra neural model was used.
- E uses the production strict trained guard, ECAPA-TDNN, WeSpeaker
  voxceleb_resnet34_LM, telephone_mean.npy, telephone_verifier.npz and
  sherpa-onnx pyannote segmentation 3.0. Caller isolation remains off.
  VoxLock, Sortformer and SepFormer do not process these waveforms.

## Interpretation

Patient availability counts recordings with at least one nonempty hypothesis.
It cannot detect missing words, wrong speakers inside a recording or meaning.
First/last samples measure span coverage only. Silence at the edges can be valid.
Turn counts can exceed recordings. A stop is forced at a file boundary.
Do not use extracted clips to infer natural response timing, interruption safety,
early cutoffs, or language-specific recognition accuracy.

Times use the real capture clock for paced C/D/E. Delay measures completion of the
final empty feed relative to the nominal recording end, including backlog even
for empty results. It can be short if earlier turns have already completed.
A/B/P delay measures whole batch work after receipt. Active RTF divides summed
processing time by audio duration, excluding pacing, model setup and input I/O.
Process CPU seconds divided by observed wall seconds yield CPU percent with
100% per logical core. Peak working set covers all models in one process.

Stress tests use two duration-selected targets with reviewed competing sources.
Identical samples go to all five arms with independent pre-target guard snapshots.
Quiet copies use −20 dB gain. Synthetic fan, AC and traffic use seeded colored
noise at +5 dB SNR with tones or amplitude modulation. Channel damage applies
coarse quantization and periodic 20 ms dropouts. Background speech uses 0 dB SIR.
The echo proxy is delayed competing speech at +6 dB SIR with 120 ms delay.
Exact matches to nonempty clean predictions indicate consistency only.
Neither a playback reference nor provider tracks were available. Leave actual
routing, cancellation and playback interruption tests pending the integration team.
Browser microphone processing supplies no evidence for telephone capabilities.

## Blind review

Use headphones in private. The shortest 19 reviewed samples plus the longest
minimize listening time while including all sub-second examples and a long turn.
Listen before viewing any model outputs.

~~~powershell
python -m benchmarks.phase4a_review $root --listen
python -m benchmarks.phase4a_review $root --score
~~~

Enter verbatim words in original script including hesitations. Enter alone repeats,
a single hyphen skips, Ctrl+C pauses. Mark mixed or other languages separately.
Optional tags cover yes/no, names, dates or digits, and hesitation. Keep references
local. The scorer checks the panel binding, scores Bengali-only labels and includes
empty predictions. It uses NFC, case folding, punctuation as spaces, whitespace
words and nonspace Unicode code points. It reports minimum edit deletions,
insertions and substitutions, WER, CER and exact first/last token matches.
An unresolved number spelling or name needs human adjudication.

## Controlled Windows microphone drill

Use consenting testers and fictional examples in a private room. No patient data.
Run the following in that same PowerShell environment.

~~~powershell
python -m benchmarks.phase4a_mic
~~~

1. Select the default Windows microphone. Type MIC only when ready. Capture runs
   for 12 s at 16 kHz mono. Start after the cue, finish by eight seconds and let
   the microphone capture actual room silence. Enter at the next prompt exits.
2. Live Smart Turn + adaptive processing runs first. Adaptive alone replays the
   same in-memory audio once. Fixed silence opportunities follow. The console
   prints provisional text, decision sample time and wall availability. A forced
   stop indicates no earlier closure for that turn. No audio files are saved.
3. Try “হ্যাঁ”, “না”, “ডাক্তার … সেন”, “আগামী মঙ্গলবার … সকাল দশটায়”,
   “আমার … মানে … তিন দিন ধরে জ্বর”, “আমি যদি …” and a complete enquiry.
   Repeat with natural pauses, a mid-sentence correction, a quiet opening,
   a second person interrupting with consent, and different speaking rates.
   Include consenting older speakers before drawing age-related conclusions.
4. Have an independent observer mark intended turn ends and resumed phrases
   relative to the capture cue. Compare decisions before intended completion,
   missed or forced closures, and signed delay from intended end. Predefine a
   late threshold before testing. Report wall delay separately from sample time.
   Repeat across contexts before changing FAQ defaults. This drill cannot test
   telephone barge-in, network delay or bot echo.
