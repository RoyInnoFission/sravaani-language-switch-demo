# Phase 6B · Paired development results

**Keep G experimental.** The original panel shows a tradeoff between
splitting an unfinished thought and merging distinct replies. Additional
pause tests reuse one source repeatedly and favor holding an empty draft.
They cannot override the result on distinct requests.

## Design

The six Phase 6A development sequences use 11 reviewed Malda patient clips.
The existing loader reads the original 8 kHz sources and uses the same 16 kHz
model input. No held-out audio or reconstructed microphone takes. Within a
scenario all arms receive identical PCM in 160 ms packets, the same expected
reply setting and a fresh session. Order rotates. A is adaptive, C acoustic,
D acoustic plus pace, E context-aware and G hybrid. Each control interprets
the setting as before. The tied decisions of C and D on several clips are
expected for strong Smart Turn scores. Speaker and action paths are off.

Boundaries are fixed by construction before decoding. Three sequences use
four open replies, three short replies and four replies in doctor context,
with 1200, 800 and 1000 ms inserted gaps respectively. Three other recordings
have a single internal midpoint pause of 850, 1450 or 1850 ms under question,
description or open context. Every sequence has a 4500 ms final gap.
These are controlled interruptions and separate clip trials. The internal
cuts can fall inside words.

The extension repeats one of these sources with internal gaps in doctor
and date/time contexts (850 and 1150 ms each), telephone (1400 ms),
description (1750 ms) and open reply (1150 ms). It also replays the
four-reply entity sequence in question context. These are timing probes.
No semantic labels for the spoken words, actual corrections, numbers or
questions were inferred from context. The seven interruption probes on
the reused source are highly correlated.

An expected boundary matches the first automatic endpoint from source end
inclusive to the next onset exclusive. Every cut inside a source counts as
premature, including silence artificially inserted inside it. Fragmented
counts affected source spans. Merged counts missing nonfinal separators.
Intact requires its own match, the previous separator if applicable and no
premature cut. Text counts windows containing a nonempty card. Intact with
text additionally requires intact timing. No word accuracy follows from
these metrics. Empty automatic events count in every boundary calculation.
Forced stops are excluded.

## Original six scenarios

| Arm | Intact /14 | Matched | Missed | Merged | Early | Fragmented | Empty | Windows with text | Intact with text | Short with text /3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 8 | 11 | 3 | 3 | 2 | 2 | 3 | 10 | 7 | 2 |
| C | 12 | 14 | 0 | 0 | 2 | 2 | 2 | 13 | 11 | 3 |
| D | 12 | 14 | 0 | 0 | 2 | 2 | 2 | 13 | 11 | 3 |
| E | 12 | 14 | 0 | 0 | 2 | 2 | 3 | 12 | 10 | 2 |
| G | 10 | 12 | 2 | 2 | 1 | 1 | 1 | 12 | 10 | 3 |

* G separated all four open requests with 700 ms waits. It returned short
  replies at 500, 500 and 1600 ms selected silence. The last draft scored
  about 0.04 and did not match an acknowledgment. This panel does not
  exercise the new 640 ms weak-score shortcut.
* G kept just one of four replies intact in doctor context. An empty draft
  elicited 1800 ms and a subsequent repetition elicited 2500 ms. Two
  separators were missed. E kept all four intact, with one empty event.
  Absence of an empty event on G here cannot establish speech recovery.
* All five kept the 850 ms question-context pause. A and G alone kept the
  1450 ms description together. G selected 2563 ms at the final boundary.
* All five split at the 1850 ms interruption. G saw a VAD offset at 1.888 s
  and Smart Turn about 0.96, but the draft was empty. It cut at 3.488 s
  with no_transcript and then produced text at 6.140 s. This is an early
  empty boundary even though the expected end also matched. It illustrates
  a possible mechanism for the older microphone report. The original take
  lacks a saved event trace so its cause remains unconfirmed.

## Scripted evidence checks

These are deterministic rule tests with hypothetical, stable drafts at
400 ms per token and supplied acoustic scores. They exclude CTC tails,
VAD revisions, rising-onset extensions and decoder timing. The two weak
inputs approximate the local short-answer observations. C compares against
0.50 and D treats scores below 0.40 as weak. These rules explain the delay.
The recordings do not establish why the acoustic model itself scored low.

| Fixture | Score | A ms | C ms | D ms | E ms | G ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Negative confirmation | .08 | 200 | 2000 | 1600 | 1600 | 640 |
| Thanks | .23 | 3200 | 2000 | 1600 | 1600 | 640 |
| Question | .95 | 900 | 500 | 500 | 500 | 500 |
| Open temporal clause | .95 | 2300 | 500 | 500 | 500 | 2100 |
| Connector | .95 | 2250 | 500 | 500 | 500 | 2100 |
| Partial digits | .95 | 800 | 500 | 500 | 800 | 2400 |
| Ten digits | .95 | 800 | 500 | 500 | 800 | 1000 |
| Symptom clause | .95 | 2300 | 500 | 500 | 1000 | 2300 |
| Separate request | .95 | 900 | 500 | 500 | 500 | 700 |

Each correction test has a first entity, a repair marker and a replacement.
A pass requires waiting through the first gap and a 1450 ms gap after
the marker, then closing within 3000 ms. There are three entity types
and four markers per gap. All scores are deliberately high (0.95).

| First gap | A /12 | C /12 | D /12 | E /12 | G /12 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 650 ms | 6 | 0 | 0 | 0 | 12 |
| 850 ms | 0 | 0 | 0 | 0 | 12 |
| 1150 ms | 0 | 0 | 0 | 0 | 0 |
| 1450 ms | 0 | 0 | 0 | 0 | 0 |

Natural self-corrections preserved by G remain unmeasured. A recognized
entity may expire before a repair begins. A later repair flag requires
human reconfirmation. No patient record or prior turn is changed.

## Combined panel and failure analysis

All 14 scenarios ran on all five arms in 837.41 s, with 155.10 s of
audio per arm. The extension adds 11 expected windows. Intact counts
on the extension alone were A 4, C 4, D 4, E 4 and G 7.

| Arm | Intact /25 | Matched | Missed | Merged | Early | Fragmented | Empty | Text windows | Intact with text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 12 | 21 | 4 | 4 | 7 | 7 | 8 | 20 | 11 |
| C | 16 | 25 | 0 | 0 | 9 | 9 | 10 | 23 | 14 |
| D | 16 | 25 | 0 | 0 | 9 | 9 | 10 | 23 | 14 |
| E | 16 | 25 | 0 | 0 | 9 | 9 | 11 | 22 | 13 |
| G | 17 | 21 | 4 | 4 | 2 | 2 | 2 | 21 | 17 |

No forced stops contributed. All seven added internal pauses yielded text
for all five arms. G kept six intact, A two and C/D/E zero. The first
half of that reused source produced an empty draft. G held 1800 ms in
the four name/date probes and 2400 ms for the ambiguous number. It also
held through the 1150 ms open pause. At 1750 ms in description context,
the 1600 ms empty-draft fallback took precedence over description grace
and caused an empty cut. Both premature G events were no_transcript.

The question-context sequence revealed the opposite failure. G kept
one of four intact versus four for C/D/E. An empty draft and a repeated
tail overrode strong acoustics, losing two separators on the same
source sequence that troubled doctor context. This is a risk for quick
successive questions. There is no evidence that the omitted turns were
recovered word for word. The small combined gain depends on repeated
pause probes. G fails the acceptance criterion for reliably separating
independent requests.

## Timing

All figures are p50/p95 milliseconds. Matched lag is the first matched
sample minus the designated source end, divided by 16. VAD wait is the
actual cut minus Silero offset on the same sample clock. The remaining
columns use every automatic event except that text return requires words.
Packet alignment measures the packet edge beyond the cut. Queue is the
difference between scheduled and actual feed start. Decision work runs
from feed start to boundary selection. Finalization runs from selection
to stream advance. Return is wall time from the scheduled VAD offset to
a nonempty feed response. Percentiles are not additive.

| Arm | Matched lag | VAD wait | Alignment | Queue | Decision | Finalization | Text return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 784/2361 | 885/1979 | 94/152 | 1/2522 | 5/54 | 1/985 | 1328/6775 |
| C | 484/530 | 500/500 | 44/152 | 30/1915 | 7/61 | 3/1113 | 1193/4307 |
| D | 484/530 | 500/500 | 56/152 | 1/1830 | 5/50 | 3/1098 | 1174/4140 |
| E | 502/1016 | 800/1000 | 64/222 | 57/1523 | 8/46 | 1/1754 | 1014/4097 |
| G | 1076/2577 | 1200/2557 | 93/143 | 287/6838 | 16/40 | 397/2230 | 1920/12311 |

G has materially longer waits and a severe queue tail on this machine.
The single pass ran on a shared development computer with variable load,
including concurrent development checks. Timing is descriptive and cannot
isolate the cost of a rule. No computational optimization was attempted.

## Reproduce locally

Use the [offline setup](phase6b.md) without starting the microphone server.
Supply the authorized local input directory in the PowerShell variable $root.
The benchmark needs the existing private development reviews.

~~~powershell
python -m benchmarks.phase6b $root
python -m benchmarks.phase6b
python -m benchmarks.phase6b_cues
python -m unittest discover
node benchmarks/test_phase01.js
~~~

The first command overwrites only the local Phase 6B measurement file.
The no-argument command reads it without running the models. The watchdog
stops the experiment after 895 seconds and summaries use complete pairs.
No raw audio, private drafts, reviewer records or embeddings are published.
Before any integration, independently test back-to-back questions, weak
acknowledgments, a pause with no recognized opening words, and a correction
beyond one second. Keep the existing defaults pending that review.
