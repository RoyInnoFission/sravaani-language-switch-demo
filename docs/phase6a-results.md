# Phase 6A • controlled development replay

**No replacement approved.** C and D preserved the most independently
separated replies with short-reply text. Both split two of three
continuations. A protected one additional continuation but missed three
designated gaps. The Bengali cue experiment did not improve on E here.

## Reproduce

Use the [lab environment](phase6a.md), existing private development
reviews and the authorized input root. No human endpoint annotations are
supplied with the segmented clips.

~~~powershell
$root = 'D:\VAANI\VAANI Data created2026-10\2026-10-04\in'
python -m benchmarks.phase6a $root
python -m benchmarks.phase6a_sweep $root
python -m benchmarks.phase6a
~~~

The main run used 11 reviewed patient recordings, the first four reviewed
patient sources in each of two development groups and three isolated
subsecond sources. Original files were untouched. The existing reader
resampled 8 kHz to 16 kHz. No held-out calls or human microphone takes
were used. Output in ignored .local-demo/phase6a contains timing and
diagnostic events, no recognized words from these benchmark runs.

The test plan was constructed independently of the models. Each arm
processed the same 77.21 s at 160 ms packet cadence. Order alternated by
scenario. The main run took 471.0 s. Six scenarios per arm included
three separate-reply sequences with 1200, 800 and 1000 ms inserted gaps
(general, confirmation, doctor context) and three single-source scenarios
with 850, 1450 and 1850 ms of exact zeros inserted at their sample
midpoints (question, description, general). Inserts preserved all original
samples. A midpoint can fall inside a word. No missing conversational
silences were reconstructed. A 4500 ms terminal gap tested natural
automatic release before explicit finish. Reply contexts were assigned
for stress testing and are not labels for the words in a recording.

## Audio-clock results

| Arm | Expected gaps hit /14 | Missed /14 | Internal gaps bridged /8 | Early cuts / automatic cuts | Fragmented /14 | Intact /14 | Protected pauses /3 | Text in expected gap /14 | Short text /3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A existing | 11 | 3 | 3 | 2/13 | 2 | 8 | 2 | 10 | 2 |
| B fixed | 14 | 0 | 0 | 3/17 | 3 | 11 | 0 | 13 | 2 |
| C Smart | 14 | 0 | 0 | 2/16 | 2 | 12 | 1 | 13 | 3 |
| D acoustic + pace | 14 | 0 | 0 | 2/16 | 2 | 12 | 1 | 13 | 3 |
| E context | 14 | 0 | 0 | 2/16 | 2 | 12 | 1 | 12 | 2 |
| F Bengali cues | 14 | 0 | 0 | 2/16 | 2 | 12 | 1 | 12 | 2 |

One hit per designated post-source gap. A forced stop never counts. An
early cut is an automatic endpoint inside the source span, including an
injected mid-source pause. Fragmentation counts affected source spans once.
A missing inter-source gap is a merge proxy, even if a following late cut
or empty result complicates the transcript. An intact reply has its own
end, a preceding separator if applicable, and no cut inside. Counts include
empty decoder events because those still close the buffer. Text availability
is separate. A's two early cuts were empty. C–F returned text at the
1450 ms early cut and no text at the 1850 ms cut. None of these counts
measures preservation of individual words.

For A, missed windows were 21.4%, bridged gaps 37.5%, premature events
15.4% and fragmented spans 14.3%. For C–F the corresponding figures were
0%, 0%, 12.5% and 14.3%. B fragmented 21.4% of spans. No natural endpoint
rate is implied. The first and third sequences include four sources
each. The doctor-context sequence yielded text in 3/4 gaps for A and C–F,
4/4 for B. There are no independent name, date, digit or semantic labels.
Those categories require the guided microphone review.

## Timing in milliseconds, p50 / p95

| Arm | Error from designated end | Silence from VAD offset | Packet alignment | Queue | Processing to decision | Work after decision | VAD to nonempty server card |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 736/2469 | 800/2451 | 93/154 | 1/731 | 5/22 | 1/320 | 970/2821 |
| B | 584/627 | 600/600 | 56/137 | 1/234 | 1/10 | 118/503 | 824/1403 |
| C | 484/1022 | 500/875 | 82/152 | 1/311 | 6/34 | 1/502 | 749/1858 |
| D | 484/882 | 500/775 | 88/152 | 1/387 | 9/25 | 62/434 | 777/1724 |
| E | 500/1209 | 500/1150 | 70/143 | 1/375 | 8/30 | 1/436 | 908/1377 |
| F | 500/1209 | 500/1150 | 70/143 | 1/1619 | 8/29 | 1/654 | 989/2785 |

Error uses the first matched boundary minus the constructed source end.
Silence uses the system's detected offset. They differ when an original
clip contains padding or VAD revises an edge. Packet alignment is audio
captured beyond the selected boundary. Queue is packet-start lateness
relative to scheduled capture. Processing runs from packet entry until
the boundary is computed. Post-decision work runs to buffer advance.
These are observations on individual events, not additive percentiles.
Nonempty return includes queueing and final decoder work. The browser
adds capture, loopback and display scheduling, measured separately in
the lab at the card update. No browser display delay for a patient call
is inferred from the offline replay.

## Findings

A produced two boundaries for the four-request sequence. At approximately
12.16 and 16.93 s its bn_continuation rule chose 2160 and 2550 ms despite
completion scores of .9759 and .9719. The 1200 ms gaps were too short
for those waits. This reproduces the grouping in a controlled setting.
It does not assign a cause to the unannotated 74.26 s microphone take.

Smart Turn ran 15 times in A, zero in B and 20 times each in C–F.
Median completion was about .97 across scored arms. Invocation wall
p50/p95 in ms was 66/91 for A, 44/127 for C, 52/143 for D, 50/142 for E
and 60/197 for F. Candidate scoring often preceded the closing packet.
At the 1450 and 1850 ms interruptions, high scores near .979 and .960
sent C–F down faster paths. C and D recovered all three short texts.
This panel supports testing both against A, without selecting a production
policy. The small sample, repeated sources and variable CPU load preclude
strong rankings.

## Sensitivity and validation

The additional 137.6 s sensitivity run brought combined execution to
608.6 s. Varying E's non-low confirmation delay across 200, 320, 400
and 500 ms yielded three gap hits each and 2, 2, 2 and 3 nonempty reply
windows respectively. The longer delay did not establish better wording.
Changing C's probability cutoff to .40, .50 or .80 found four of four
doctor-context gaps with three text windows. At .95 this fell to three
gaps with two text windows. All four cutoffs preserved the 850 ms pause.
These checks reuse development sources and do not justify new defaults.

The test plan deliberately awards no intact credit to a late cut inside a
following request, nor to a final boundary after an earlier fragment.
The intact metric was recomputed from the recorded sample events against
the same construction plan. The final UI suppresses empty stop events
without an active speech offset and clears stale candidate labels on
resumption. Automatic boundary measurements exclude forced stops.
368 Python regressions and the JavaScript worklet and syntax checks passed.

An isolated Edge test with fictional simulated microphone input verified
the six configurations, twelve prompt options, unchanged hashes for all
26 audio packets during replay, listening and marking, undo, mark
retention across arms, forgetting the take and mobile-width layout.
This was a browser integration test only. Human evaluation is pending.
