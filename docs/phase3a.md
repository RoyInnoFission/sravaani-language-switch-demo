# Phase 3A • independent VoxLock replay

Offline research only. No assistant connection or production switch. The baseline is
[Phase 2B](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/1f175d6d09fe5e39967ea80b9c840a70f2019ac6).
Return to that revision to remove the experiment. No runtime files change.

## Audit

The installed voxlock 1.3.1 package runs the original v2 INT8 model on CPU with
two threads. The [source license](https://github.com/arbazsiddiqui/voxlock/blob/main/LICENSE)
and [pinned checkpoint card](https://huggingface.co/arbazsiddiqui/voxlock/blob/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/README.md)
declare Apache-2.0. Check enroll.onnx and chunk_int8.onnx against the local revision
and [SHA-256 manifest](../benchmarks/phase01-models.json) before replay.

The [streaming guide](https://github.com/arbazsiddiqui/voxlock#streaming) and
[core](https://github.com/arbazsiddiqui/voxlock/blob/main/voxlock/core.py)
use 16 kHz mono float input. A known speaker supplies three seconds.
The stream carries enrollment keys, recurrent state and overlap buffers.
Flush drains the 24 ms context and resets segment counters while retaining
recurrent state in this version. Live mode initially passes input through,
collects 300 selected 10 ms frames above an adaptive noise floor, then
warms the stream from buffered history and fades over 10 ms. The first
adequate source can win regardless of identity.
[Pipecat](https://github.com/arbazsiddiqui/voxlock/blob/main/examples/pipecat_bot.py)
filters input ahead of VAD. [LiveKit](https://github.com/arbazsiddiqui/voxlock/blob/main/examples/livekit_agent.py)
shares loaded weights with session-specific input filtering. No cloud example runs here.

In the baseline, run_live_test.py and voicebot_worker.py default isolation off.
With it enabled, playback/speech_check.py collects corroborated speaker banks
using ECAPA and WeSpeaker. playback/caller_isolation.py prepares a template
from two turns totaling at least 1.6 seconds and can repeat short evidence to
reach three seconds. A guard copies the template between turns once ready.
State persists across VAD fragments within the stream. A new worker stream
creates a new guard even when caller identity is cached. Failure can pass raw
audio. playback/turn_routing.py keeps raw evidence for VAD and speaker checks,
can use original audio for strong clean matches, and gates transcript commitment.
The [caller-continuity implementation](https://github.com/RoyInnoFission/sravaani-language-switch-demo/blob/4919aaa3100b1640fb08dc8a643670ab23d30204/playback/caller_isolation.py)
also defaults to opt-in isolation in its launcher, requires three seconds and
mutes unavailable extraction. Its segment checks are separate from streaming isolation.

## Local reproduction

Use the existing pinned ASR environment with Python 3.11+, local models, bound
development reviews and Phase 1B diagnostics. Set $root privately to the data directory.

~~~powershell
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:SRAVAANI_CALLER_FUSION='trained'
$env:SRAVAANI_REQUIRE_CALLER_MATCH='on'
python -m benchmarks.phase3a $root
python -m benchmarks.phase3a_report
python -m unittest discover
node benchmarks/test_phase01.js
~~~

The development manifest caps the input pool. Review integrity checks also
read unselected development files. A watchdog stops replay after 830 seconds.
Only complete runs can be summarized. Keep .local-demo/phase3a/results.json
and all terminal output private. Results include diagnostic scores and timing,
without audio, text, paths, embeddings or names.

## Protocol

* A decodes the original signal. B runs the guarded FAQ replay with 160 ms
  pacing, strict trained fusion and default final passes. It sees the actual
  opening without oracle identity. A, C, D and E share mixed SraVaani decode
  on complete segments. Only B includes production turn selection.
* C uses the first eligible reviewed patient recording passing the earlier
  quality screen. Select the earliest maximum-support contiguous three seconds
  without repetition. Separate fully VAD-supported windows from those with
  pauses. Exclude that entire recording from probes within each panel. A source
  may serve another role in an independent panel. Flag weaker probes separately.
* D uses upstream live enrollment on the full independent opening. Skip
  unlocked sessions to prevent self-enrollment on a probe. Separately start
  fresh live streams on reviewed target or confirmed competing sources and
  check lock before any second voice arrives. Roles can overlap across trials.
* E repeats C with asynchronous ECAPA and WeSpeaker cosine diagnostics on the
  first 800 ms or shorter complete probe. Collect completion at flush, then
  wait outside extraction timing. Scores have no effect on routing.
* Feed 40 ms packets in recording order. Flush each known end without filling
  unknown gaps. Cross-recording state is a simulation. Compare a fresh stream
  per recording and forced resets about every 800 ms within recordings.
  Reset controls measure signal and decode effects without pacing.
* Restart each stress trial from the same post-opening state. Use reviewed
  different-speaker controls, whole-recording power ratios of 0 and −6 dB for
  synthetic aligned mixtures with shared peak attenuation, −20 dB quiet copies
  and contiguous 300 and 650 ms maximum-support crops. These are dependent
  trials. No language, intelligibility or natural conversation inference follows.

## Reading the results

Text means nonempty output. Report guard rejections separately. For clean audio,
weight 20 ms windows by supported samples and count retained energy when output
power is at least 1% of input over that mask. This is a proxy without human
boundaries. Report centered SI-SDR against the clean signal and improvement
only for mixtures. Estimate residual background gain by joint least-squares
projection on both sources. Other-only gain measures total output power relative
to input. Attenuation cannot establish authorization or word-level privacy.

Active real-time factor divides summed work by audio duration. A measures decode,
B timed feed calls, C–E push plus flush excluding setup and decode. CPU seconds
cover the extraction interval including concurrent diagnostics. Peak working
set covers the whole process. Packet latency measures push time and completion
relative to packet due time including backlog. Separate flush, decoding and B
finalization percentiles use entire trials. These scopes differ. Neither
percentile addition nor packet runtime gives end-to-end conversational latency.
