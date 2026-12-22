# Phase 5B development results

**Keep the default unchanged.** No candidate met the joint cost, caller
preservation and background protection requirements. The fastest guarded
path spent very little time extracting and produced only one final card.
The lightweight verification arm F remains unsupported.

## Design

Run from the [local lab environment](phase5b.md) with $root pointing to
the original authorized Malda development input, existing private reviews
and pinned models.

~~~powershell
python -m benchmarks.phase5b $root
python -m benchmarks.phase5b $root --extra
python -m benchmarks.phase5b_report
~~~

The main benchmark took 501 s including initialization. It loaded the
same twelve reviewed development sources as 5A. The continuous test used
five unique files from the first eligible reviewed series, with four caller
clips including two designated references and one independently confirmed
different-speaker control. A synthetic 0 dB mixture reused the last patient
probe and the control. Each source was followed by **1.2 s synthetic
silence**. This 31.6 s constructed timeline tests persistent state and load.
It is not a natural call. Each arm ran twice in forward and reverse order.
All 14 runs balanced 505600 input and output samples including delayed
tails. Original 8 kHz files and review splits were unchanged. The frozen
evaluation panel was excluded. No human microphone recording was imported.
The earlier 92.66 s incomplete native run and the 133.12 s observation
were historical context only.

## Paired timings in execution order

Values in triples are p50/p95/p99 in ms. Peak is maximum packet-start
lateness. Run is the longest consecutive late span above 160 ms, in seconds
of scheduled packets. Drain is wall time beyond the last scheduled sample.
Packet includes finish. Draft measures from the current input packet due
time to a changed draft, excluding earlier acoustic context and extractor
lookahead. Text is last detected speech to a returned card containing text,
including held text. Worker measures queue and speaker analysis, separate
from card delivery. No acoustic end annotations or independent reference
transcripts exist here. Browser capture, transport and page rendering are
excluded. CPU is process percentage per logical core, RAM is the final
sampled working set of the shared benchmark process in MiB.

| Arm | Active RTF | Paced RTF | CPU % | RAM | Peak ms | Run s | Drain ms | Packet | Draft | Text | Worker |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| S | 0.532 | 1.0 | 255.4 | 3228.7 | 1105.7 | 1.9 | 4.6 | 11/311/691 | 237/946/1199 | 952/1364/1415 | - |
| R | 0.284 | 1.004 | 94.5 | 3584.3 | 414.9 | 0.5 | 115.9 | 14/206/393 | - | 1055/1055/1055 | - |
| A | 0.604 | 1.003 | 272.9 | 3677.3 | 930.5 | 1.8 | 102.6 | 54/357/643 | 207/803/1032 | 1098/1250/1265 | 786/1137/1165 |
| B | 0.625 | 1.003 | 272.1 | 3678.1 | 1014.3 | 2.2 | 109.4 | 59/354/752 | 210/887/1147 | 1190/1440/1455 | 768/1060/1086 |
| C | 0.62 | 1.006 | 230.0 | 3864.7 | 1151.5 | 2.4 | 174.8 | 50/367/694 | 223/982/1260 | 1253/1406/1412 | 757/1169/1211 |
| D | 0.626 | 1.004 | 224.3 | 3724.9 | 1172.9 | 2.2 | 119.4 | 62/344/732 | 214/983/1268 | 1218/1461/1472 | 701/1102/1140 |
| E | 0.687 | 1.009 | 187.1 | 3718.5 | 1645.6 | 3.7 | 268.9 | 9/536/991 | 437/932/1577 | 1328/1852/1907 | 753/1010/1028 |
| E | 0.9 | 1.092 | 228.9 | 3272.4 | 5837.4 | 19.0 | 2920.7 | 10/690/1263 | 569/4555/4641 | 4853/6554/6672 | 807/1602/1701 |
| D | 1.158 | 1.408 | 228.9 | 3225.7 | 12850.1 | 8.6 | 12905.0 | 69/765/1463 | 340/9815/11329 | 3315/11591/12646 | 1150/2964/3179 |
| C | 1.272 | 1.305 | 291.8 | 3222.3 | 9607.2 | 29.9 | 9629.2 | 97/838/1630 | 2694/8796/9106 | 8316/10204/10358 | 2811/3755/3756 |
| B | 1.328 | 1.442 | 290.2 | 3548.1 | 13909.9 | 17.8 | 13963.8 | 161/678/1097 | 909/12479/13089 | 7160/13833/14267 | 2643/3895/3951 |
| A | 1.012 | 1.123 | 358.9 | 3546.6 | 4032.6 | 17.8 | 3900.7 | 96/670/1274 | 778/3966/4078 | 4243/4796/4819 | 2649/3584/3586 |
| R | 0.295 | 1.008 | 98.9 | 3580.1 | 448.1 | 1.0 | 249.0 | 13/203/408 | - | 1088/1088/1088 | - |
| S | 0.477 | 1.0 | 232.6 | 3270.0 | 934.3 | 1.8 | 3.9 | 11/279/624 | 214/845/1049 | 918/1140/1168 | - |

Active RTF sums synchronous feed and finish durations per second of input.
Paced RTF includes scheduled waiting. The reverse pass slowed markedly,
especially B–D. No temperature or competing-process control was available.
Averages do not establish statistical differences. Endpoint quantiles cover
very few events, particularly R with only one nonempty card per pass.

## Mean wall milliseconds per timeline

| Arm | Active RTF | Streaming encoder | Silero | Smart Turn | VoxLock chunk network | ECAPA | WeSpeaker | pyannote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S | .504 | 11962 | 1631 | 498 | — | — | — | — |
| R | .290 | 5651 | 1689 | 358 | 299 | unmeasured | unmeasured | unmeasured |
| A | .808 | 15528 | 2111 | 688 | 5179 | 3578 | 1361 | 997 |
| B | .976 | 15863 | 2203 | 670 | 10064 | 3756 | 1392 | 1013 |
| C | .946 | 19195 | 2370 | 705 | 5588 | 3862 | 1336 | 1030 |
| D | .892 | 15023 | 1648 | 723 | 8876 | 2441 | 1003 | 861 |
| E | .794 | 10984 | 1575 | 511 | 10524 | 1586 | 815 | 593 |

These counters overlap. The report command provides call counts and
calling-thread CPU. The final dashboard adds strict speaker counters,
capture timing and current-block annotations after the main run. The added
E veto only holds uncertain results. E had no release candidates in the
main run. Additional instrumentation can change scheduling.

## Decisions and routing

Each timeline produced four cards. The opening remained a separate event,
the second opening and two subsequent patient recordings fell into one
card interval, a third interval covered the other speaker and the last
included the control tail and synthetic mixture. These assignments use
sample ranges between cards, not word-level attribution. The endpoint
policy did not consistently split the inserted gaps. There was no evidence
of dropped PCM. Word omissions and premature cuts cannot be inferred from
sample balance.

* S produced four text cards per run including the control. R held the
  opening, rejected the merged interval for overlap, rejected the control
  and finalized the last interval as reference_ready. It activated only
  for the final 0.72 s (five zero-only pushes plus flush). This cannot
  demonstrate successful isolation. No traced matched_original reread
  occurred in the paired trials.
* A–E retained four text cards per run, including the opening and the
  control, all provisional. No pair formed. A trusted 3 s extraction sample
  was available but the merged interval was ineligible as a second trusted
  turn. This prevents assessment of ordinary learned-reference acceptance.
  Neither the control draft nor the mixed-interval final proves which
  individual words leaked. There was no assistant delivery.
* A–D each used one stream, 67 pushes, one flush, 68 neural runs, no
  buffer-only calls and 16 digital-zero pushes. Each extracted 10.64 s.
  E began earlier, extracted 22.8/22.64 s and had 36 pushes plus one flush,
  37 neural runs and six zero-only pushes each time. Fewer calls covered
  more audio and did not imply less computation. No duplicate stream
  initialization was observed.
* A used 95/91 streaming encoder calls versus R's 63 on the first pass.
  In forward A there were 49 routing crop batches, 27 caption calls,
  13 span reads and six onset rereads, plus six Bengali proposals, one
  early Bengali pass and three English checks outside that streaming
  count. The added exact cache found zero identical span requests in any
  main run. Overlapping spans often differed in context. C preserved
  routed PCM and card text exactly against A in both orders but increased
  mean work. B and D changed both waveform and text in each order.
  No indication of which wording was better is available.
* D reduced forward CPU from 272.9% to 224.3% with worse latency and a
  higher active RTF. E reduced mean active RTF by about 1.7% relative
  to A but worsened draft and endpoint delay in both orders. Its earlier
  activation confounds a pure bypass comparison. Neither establishes a
  deployable speedup.

## References supplied before playback

The supplemental checks lasted 162.6 s, for 663.6 s combined. The same
two disjoint whole caller recordings passed the dual agreement screen.
These are offline oracle references. The experiment bypassed online
reference eligibility, supplied a continuous three-second region from the
first recording and replayed only later probes, the control and the
synthetic mix. It did not train on or enroll the queries. These sequential
runs had no reverse repeat. CPU conditions varied.

| Arm | Active RTF | Process CPU % | Last speech to text p95 ms | Max schedule lag ms | Neural calls | Extracted-source decoder events |
|---|---:|---:|---:|---:|---:|---:|
| A | .805 | 336 | 2259 | 1311 | 116 | 66/66 |
| B | .901 | 346 | 3016 | 1861 | 116 | 67/67 |
| D | .943 | 305 | 3181 | 2263 | 116 | 64/64 |
| E | 3.267 | 152 | 42616 | 40880 | 30 | 44/44 |

All four extracted all 292000 samples in one stream. All produced
provisional text on the other-speaker-only interval, even with no traced
raw input. This establishes a background-only text risk after extraction.
It does not distinguish intelligible competing words from ASR output on
residual artifacts. All held that interval and the mixed interval for
speaker conflict. Both patient probes shared one card, held for incomplete
coverage. No arm demonstrated safe caller release even with the pair.

E recorded 14 conflicting, 13 insufficient, one clean and one unverified
block. Its hysteresis never released extraction. Current-block checks
cost 14.34 s and the neural chunk network 29.03 s wall, with variable
machine load. E's 40.88 s lag is lateness relative to the scheduled
packet clock, not queued audio duration. The offline runner drains the
whole input. The browser cancels at 30 s of actually queued audio.

A direct same-waveform VoxLock run using identical 160 ms pushes, state
initialization and flush took 5.04 s with two threads versus 6.05 s with
one. Both returned the exact input length. Peak absolute float difference
was 0.008335. Thread count did not preserve bit identity. Do not infer a
quality change from numerical differences alone.

Three additional isolated subsecond reviewed replies were tested without
anchors, in separate cold sessions. S returned two texts, R zero and A–E
two held drafts each. This measures cold-start text availability only.
The replay never used Whisper labels, word-level scoring or frozen calls.

## Disposition

Keep the two-thread VoxLock reference and existing production execution.
The exact cache showed no benefit. Thread reductions were inconsistent or
harmful. The block policy failed both its bypass and latency objectives.
Retain the trace for human evaluation of a natural continuous take,
particularly the speaker at each opening, the matched-original route,
and words from control-only audio. No new architecture is approved.

## Lab regression checks

348 Python tests passed, including clock balance, delayed tails, the
first intrusion, stale evidence, exact reuse and restoration of the
original encoder thread count. The JavaScript worklet and syntax checks
passed. A simulated microphone replay initially encountered an ONNX
allocation failure on E after several model switches. The final lab
collects expired sessions and swaps the streaming encoder under lock
instead of retaining a second copy. The repeated browser sequence then
completed S, R, A, B, C, D, E and S with identical packet hashes in memory.
The short simulated take did not establish an extraction reference.
The timed source replays exercised actual extraction. A full human
microphone trial is still needed. The main benchmark memory figures
predate the single-encoder lab change.
