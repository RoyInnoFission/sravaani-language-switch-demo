# Phase 5A development replay

**Keep the existing runtime.** Neither single encoder demonstrated reliable
preservation. Even the dual path passed one synthetic mixture at the voice
gate. That event had no text and extraction was inactive there. The one A
patient final also occurred without extraction. This panel cannot establish
that combining all three models helps.

## Reproduction and scope

Use the [lab environment](phase5a.md) with the private development review,
Phase 2B extended pairs and original local data. Set $root to the authorized
input directory. Run these commands in order.

~~~powershell
python -m benchmarks.phase5a $root
python -m benchmarks.phase5a_report
python -m benchmarks.phase5a_profile $root
~~~

The main replay took 479.09 s including startup. Twelve unique reviewed
development sources yielded 18 playbacks per arm, 53.76 s each. Two series
each used two caller openings, two later disjoint caller probes, one
reviewed different-speaker source (reused across series) and a synthetic
0 dB mixture of the last probe and that control. Also included were three
isolated subsecond replies, a control followed by a caller and one synthetic
mixed opening. No held-out audio. Original 8 kHz files stayed untouched.
The existing reader resampled for 16 kHz. Each file had its own stream
and real-time 160 ms packet schedule. Only enrollment and risk state
persisted within a series. No invented gaps or uninterrupted call claims.

R is the existing Phase 4B strict F + VoxLock, with automatic enrollment.
A–F allow operator-confirmed patient intervals on the first two clips, or
the clean caller after the background opening. No later probe contributes
to the experimental anchors. R can continue learning during probes.
This compares complete policies. R also gates decoding earlier. Keep
these differences in mind when interpreting costs.

## Speech and decisions

| Arm | Anchor pairs by control / 2 | Vox active clips / 18 | Opening text / 2 | Later patient text / 4 | Later patient finals / 4 | Short text / 3 | Control text / 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| R strict | 1 | 3 | 0 | 1 | 1 | 0 | 0 |
| A dual | 1 | 5 | 1 | 4 | 1 | 2 | 2 |
| B ECAPA | 0 | 5 | 1 | 4 | 0 | 2 | 2 |
| C WeSpeaker | 1 | 5 | 1 | 4 | 0 | 2 | 2 |
| D conditional ECAPA | 0 | 4 | 1 | 4 | 0 | 2 | 2 |
| E conditional WeSpeaker | 1 | 4 | 1 | 4 | 0 | 2 | 2 |
| F native | n/a | 5 | 1 | 4 | 0 | 2 | 2 |

Text includes held drafts. No opening, short, control or synthetic mixture
produced a final in any arm. The second enrollment clip produced text
in one of two series for A–F. Each experimental arm retained provisional
text on the background-first, following caller and mixed-first events,
plus one of two later mixes. R produced none there. R took a candidate
from both unsafe openings. No experimental arm took either, by operator
design. This is no demonstration of autonomous target discovery.

R had seven reference-required events, four other-speaker, three insufficient,
two unverified, one overlap and one reference-ready final. A had 14 missing
references, two conflicts and two all-window matches. C/E had 14 missing and
four conflicts. B/D lacked a pair throughout. F had 18 unverified decisions.
In the long-reference series the second clip achieved only 50% qualifying
coverage. The other series supplied two clean turns but no uninterrupted
3 s sample. **No experimental series had simultaneous voice anchors and
active extraction.** One matching mixed event with 100% window coverage
shows why even full VAD coverage cannot certify a pure voice. Both solo
controls yielded provisional text including one under active extraction.
These counts cannot establish word accuracy, target retention, acoustic
leakage in mixtures, false acceptance rates or endpoint cuts.

## Real-time cost

| Arm | Active RTF | CPU % | Max sampled MiB | p50 / p95 endpoint ms | Max packet lateness ms | p95 final drain ms |
|---|---:|---:|---:|---:|---:|---:|
| R | .322 | 91.3 | 3296 | 220 / 819 | 134 | 454 |
| A | .699 | 196.4 | 3271 | 822 / 2288 | 1818 | 2215 |
| B | .652 | 198.8 | 3238 | 785 / 2007 | 863 | 1926 |
| C | .730 | 217.1 | 2883 | 819 / 2535 | 1896 | 2319 |
| D | .791 | 216.4 | 2943 | 914 / 2684 | 2012 | 2651 |
| E | .678 | 210.1 | 2850 | 875 / 2267 | 1277 | 2228 |
| F | .662 | 223.3 | 2786 | 737 / 2163 | 1885 | 1916 |

Active RTF sums feed and finish wall time divided by audio duration.
Overlapping worker time is not additive. Process CPU includes per-arm
setup and pacing, 100% per logical core. Working sets share one process
(peak 3363 MiB). Endpoint delay runs from last detected speech to the
return of the card packet, including forced stops and any same-packet
drain. It can precede async adjudication. R had 18 timestamped cards
including rejects, A–F had 14 each. Independent resets prevent sustained
backlog measurement. Single ordered runs on one laptop include load and
thermal variation. Conditional operation saved one activation per series
pair. It did not consistently reduce elapsed work.

## Model timings

Cumulative wall milliseconds per arm. Dashes mean disabled or uninstrumented
in that run. Totals can overlap. The aggregate report also gives calling
thread CPU, which excludes helper threads.

| Component | R | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|---:|
| SraVaani streaming encoder | 9772 | 16967 | 16444 | 19195 | 20424 | 18368 | 19132 |
| CTC | 193 | 398 | 403 | 451 | 463 | 432 | 433 |
| Silero | 2010 | 1983 | 1916 | 1960 | 2070 | 2007 | 1864 |
| Smart Turn | 454 | 628 | 520 | 682 | 680 | 581 | 626 |
| pyannote | — | 1381 | 1433 | 1692 | 1838 | 1755 | — |
| ECAPA | — | 2951 | 2955 | — | 3825 | — | — |
| WeSpeaker | — | 1550 | — | 1892 | — | 1952 | — |
| trained reply fusion | — | 6 | — | — | — | — | — |
| VoxLock push and flush | — | 5660 | 5537 | 6887 | 6038 | 4612 | 6842 |
| VoxLock load + enrollment | — | 322 | 309 | 288 | 427 | 270 | 361 |
| verifier initialization | — | 1134 | 757 | 529 | 1025 | 587 | 0 |

R invoked streaming encoder/CTC 112 times, A–F 163–166. Smart Turn
ran 12 times per arm. Silero ran 374 times for R and 393 for each
experimental path. A–E ran 31 segmentation checks and 31 of each enabled
embedding model for 35 windows. A ran six trained reply scores. VoxLock
ran 116 push/flush calls in A/B/C/F and 90 in D/E. No extra model was
introduced. Removing WeSpeaker saved about 1.55 s of measured A verifier
work, but B lost the only confirmed pair. Native extraction saved verifier
work and offered no independent identity decision.

## Supplemental checks

An instrumented repeat and whole-file reference diagnostic took 116.17 s
on the same sources, bringing benchmark execution to 595.26 s. In the
repeat of R, 36 probes cost 6456 ms ECAPA, 3243 ms WeSpeaker and 2324 ms
segmentation. Legacy isolation including bypass took 3499 ms across 363
feed calls and enrollment took 47 ms. One precision encoder/CTC reread
took 335/4 ms. Repeating the first series alone with A gave eight precision
passes costing 4471/59 ms. No calls were observed at the two English
verification and reread wrappers. This supplemental timing is separate
from the main comparison.

For a diagnostic upper bound on available enrollment evidence we bypassed
online eligibility and scored whole reviewed reference recordings against
disjoint whole probes using file length for the duration feature. No
extraction or dialogue delivery occurred in this check. Even inconsistent
pairs were scored to show the effect of the screen.

| Scores only | Consistent pairs / 2 | Patient matches / 4 | Other matches / 2 | Mixture matches / 2 |
|---|---:|---:|---:|---:|
| Trained dual | 2 | 4 | 0 | 2 |
| ECAPA | 1 | 1 | 0 | 0 |
| WeSpeaker | 2 | 2 | 0 | 0 |

Whole-file dual scores support investigating the enrollment and window
policy before removing an encoder. A positive score can reflect caller
presence in a mixture. It cannot guarantee that the words belong to the
caller. The single screens have no independent calibration and the controls
are reused. Do not infer statistical superiority. The next decision needs
the human microphone comparison with actual simultaneous activation,
annotated overlap, opening speech and late requests. Keep all actions off.
