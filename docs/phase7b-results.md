# Phase 7B · Development evidence

See [diagram, policy definitions and microphone protocol](phase7b.md).
The local experiment uses the original SraVaani 1.0, Silero v6, Smart Turn
3.2, hybrid G, VoxLock and speaker models. A held card is never a booking
or an authorization. All clinical material stays local.

## Independent human observation

The operator reported audible caller speech, no audible competing video
speaker and no noticeable lost caller words on one 49.43 s H3 microphone
take. Slight breathiness or crackle was also present. Nine endpoints,
including two empty events, and unwanted provisional words remained.
This is encouraging evidence from one listener and recording.
The session-local audio was not available as a benchmark file. The prior
turns were not reconstructed from text. Its two empty events cannot be
attributed retrospectively to leakage, noise, segmentation or decoder state.

## Design

The existing selector loaded 12 reviewed development sources, eight of
which enter these tests. Each arm receives the same 16 kHz PCM converted
from the original mono 8 kHz clips. No frozen panel or unreviewed draft
is used for scoring. The independent transcription panel has no approved
word references. Report output availability, activity and timing. Caller
WER, word preservation, competitor word leakage and actual recognition
errors are unmeasured.

* Unmodified source trials use two designated enrollment replies, a later
  disjoint caller, a confirmed other speaker, and three separate short
  patient clips. They are natural telephone excerpts with no natural
  call-level timing labels. The short excerpts are in a separate unanchored
  confirmation session. They cannot share one person's enrollment.
* Synthetic trials include the two voices at 0 dB, background continuing
  after the caller, caller resumption after a 1450 ms pause, a competing
  720 ms caller crop, and a three-source mixture with two reviewed
  competitors. The quieter copy scales the same caller by 0.1. The louder
  competitor case uses −6 dB caller-to-competitor ratio. The two adverse
  opening sessions start with either another voice alone or the mixture,
  followed by caller speech. The helper is an authorized different-speaker
  control, not an actual video soundtrack.
* The main open-context timeline is 82.71 s. The other timelines are
  16.00, 11.68 and 13.58 s. Each constructed case has four seconds of
  trailing silence. Repeated clips, arms and altered gain do not increase
  independent sample size. No clinical speech is assigned an invented
  semantic label.
* An automatic cut before the designated caller source end is premature.
  A cut inside the protected internal pause fragments the caller's turn.
  A missing separator between two intended replies is a potential merge.
  A background-only endpoint is counted separately, since there is no
  intended caller event. No early or empty cuts are hidden. All audio
  times use the 16 kHz sample clock. A match after the source does not
  prove correct recognition.

## Leakage investigation

On I1, background-only audio yielded activity on [419904,437312) and
[443456,483392), a total of 3584 ms. Energy dropped by only 1.94 dB.
Raw and emitted voice comparisons conflicted with the caller. The cached
CTC margin was 2.88, the draft and final differed and a fresh decoder
also disagreed. Residual speech is plausible. A reset also changes the
available context and segmentation, so this is not evidence of a specific
stale-state defect.

The 720 ms mixed crop yielded one 416 ms emitted region [980448,987104).
Both speaker comparisons conflicted despite known caller content. The
margin was 4.28 and the draft agreed with the final, while a fresh read
differed. A high margin or matching decoder strings cannot certify who
spoke. The crop is a counterexample to using I1's quarantine tag to
discard words. I4 requires repeated qualifying activity before assigning
that tag. This is a post-hoc review-only change applied to recorded scalar
traces, developed on the same panel and awaiting independent validation.

The clean caller yielded a 2.70 margin and draft agreement despite a
substantial energy reduction. The quiet caller remained legible to the
decoder in the limited sense that a card had words. Neither low volume
nor short duration is an automatic rejection. The loud competitor case
had a 4.27 margin and agreement despite negative SI-SDR improvement.
Signal damage, real competing words and decoder artifacts can coexist.


## Acoustic evidence and time of decision

The following table uses observed endpoints from the main timeline. Delays
are milliseconds from the designated end to G's decision, including policy
wait but excluding machine delay. Gain compares total routed energy with
total input energy within each source. Only clean or quiet solo gain
measures caller attenuation directly. Mixture gain includes competitors.
SI-SDR improvement compares the emitted and input signals against the same
known scaled target. Raw I3 has zero gain change and no SI-SDR improvement.

| Case | Confirmed route delay | I3 delay | Confirmed gain dB | SI-SDR change dB |
|---|---:|---:|---:|---:|
| Clean caller | 718 | 710 | −11.21 | — |
| Other speaker alone | — | — | −1.94 | — |
| Two voices | 750 | 774 | −2.13 | +3.67 |
| Caller stops first | 4286 | 5873 | −2.69 | +2.49 |
| Caller resumes | 2670 | 972 | −1.55 | +4.74 |
| Short mixed crop | 574 | 566 | −4.37 | −12.43 |
| Three voices | 526 | 710 | −1.30 | +1.84 |
| Quiet caller | 702 | 726 | −1.00 | — |
| Loud competitor | 2618 | 742 | −4.75 | −4.12 |

For continuing interference the detected speech offset was 3586 ms
late and the policy waited another 700 ms. For resumed speech the offset
was 280 ms late and G waited 2390 ms. On the loud mixture, 18 ms of
offset error and 2600 ms of waiting have a different cause from continued
acoustic activity. An earlier raw endpoint cannot establish purity.
I2 never shortened an endpoint. Two consecutive well-supported conflicting
windows following caller evidence were not established at a trimmable
boundary. The experimental check now explicitly ends at the last inspected
sample. This safety bound was unit tested after the initial run. No active
trim was measured on this panel.

The clean caller's absolute output SI-SDR was −8.70 dB and the scaled
quiet copy's was +17.95 dB. Even without competing speech the extractor
can damage a source. These are two levels and positions of the same
utterance in a stateful stream. This comparison does not isolate gain
from preceding history. Do not infer improved caller recognition from
the lower loss on the quieter copy.


## Main paired comparison

| Arm | Designated caller cases with text | Other-only text | High priority review cases | Automatic cuts | Empty | Early | Missing separator |
|---|---:|---:|---|---:|---:|---:|---:|
| I0 H3 | 8/8 | 1/1 | unavailable | 11 | 0 | 0 | 0 |
| I1 residual | 8/8 | 1/1 | other, short mixture | 11 | 0 | 0 | 0 |
| I2 trailing protection | 8/8 | 1/1 | other, short mixture | 11 | 0 | 0 | 0 |
| I3 guided attempt | 8/8 | 1/1 | inactive | 11 | 0 | 0 | 0 |
| I4 confirmed review | 8/8 | 1/1 | other | 11 | 0 | 0 | 0 |

Each row includes two opening events in the cut count. One spurious onset
and text event occurred per arm on the competitor alone. No internal split
or duplicate caller event was observed. All 11 cards per arm stayed held.
None received a positive whole-card speaker presence verdict, even for
the clean caller. A hard gate requiring that verdict would withhold **all**
eight intended caller cases. Actual action acceptance is zero by design.
A zero action count cannot estimate identity false acceptance or rejection.
No words were deleted by the new review categories. This cannot rule out
losses in VoxLock or recognition.

I0/I1/I2/I4 established two designated anchors in the only supplied pair
and started extraction at sample 125440 (7.84 s). In H3 the three-second
sample can start extraction **before** the second anchor is verified.
The second reply is therefore partly extracted. It is not scored as a new
test caller. The enrollment reference is operator designated and does
not establish purity of downstream cards.

## Processing cost

One paced run per arm on the shared development CPU. CPU is rounded
process time divided by wall time, 100% per logical core. RAM is the
maximum sampled process working set. Active RTF is time in feed divided
by duration. Paced RTF includes waiting for packets and draining work.
Queue, decision, finalization and delivery are p50/p95 in milliseconds.
Queue is input lateness at packet dispatch. Delivery measures return of
a text card relative to its detected speech offset, including wait,
backlog and recognition. It excludes browser rendering and networking.

| Arm | CPU % | MiB | Active / paced RTF | Queue | Peak queue | Decision | Finalize | Text delivery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 269 | 3121 | 0.794 / 1.001 | 66/2332 | 4018 | 7/27 | 408/866 | 2851/4822 |
| I1 | 251 | 3108 | 2.585 / 2.638 | 49412/141289 | 142645 | 15/125 | 465/2682 | 80434/142250 |
| I2 | 246 | 2945 | 2.059 / 2.083 | 94546/97413 | 99023 | 13/44 | 335/1546 | 96867/100416 |
| I3 | 305 | 2840 | 0.983 / 1.114 | 16688/29567 | 32574 | 4/95 | 485/2980 | 20645/33142 |
| I4 | 275 | 2923 | 1.341 / 1.372 | 37862/42783 | 44879 | 9/43 | 239/1555 | 40717/44798 |

The extraction buffer itself peaked at 480 samples (30 ms) when active.
The long waits reflect processing backlog. I1 and I4 ran the same acoustic
diagnostics. Their very different costs show that one sequential run per
arm cannot attribute speed differences to a review rule. I4 timing is for
the acoustic replay before post-processing review status. Synchronous
diagnostics and repeat decoding are unsuitable for immediate delivery.


## Adverse openings

The background-first timeline yielded a provisional transcript for the
wrong speaker in every arm. The background source has no valid intended
caller end. Do not count its cut as a premature patient response.
The mixed-first timeline also produced a held opening card (748 ms
after the synthetic mixture ended). Both produced one later caller
card at +732 ms. No interval was designated in either session. I3
established no usable pair and the four confirmed paths correctly
remained unassigned. Incorrect automatic enrollments were 0/2 adverse
attempts, with **no** automatic enrollment on the clean attempt either.
Contamination among successful automatic references has a zero
denominator. The two adverse openings share sources and cannot estimate
the risk from an unrelated helper answering both questions.


## Short recordings and context

Across four sessions per arm there were 17 text cards, zero releases
and one empty automatic event per arm. The paired and opening tests
used 15 of those text cards. The remaining two came from the short
panel. Total paired benchmark elapsed time was 903.65 s for 20 sessions.
Context replays below are separate runs on the same sources.

Silero detected activity on all three short recordings in all five
arms. Their durations in replay order were 550, 410 and 620 ms.
The first two produced text at +462 and +532 ms with a 500 ms wait
each. The third yielded an empty endpoint at +1556 ms despite about
480 ms of detected activity, a 5.86 tail margin, no usable draft and
a 1600 ms weak-evidence wait. No extraction or speaker rejection was
involved. Audio alone here cannot resolve intelligibility, segmentation
or recognition failure. The clips come from distinct calls. They test
pre-enrollment behavior and do not establish post-enrollment retention.

| Context | Scripted single waits meeting target | Scripted continuations meeting all targets |
|---|---:|---:|
| Explicit reply type | 15/15 | 17/17 |
| Inferred from fictional question | 15/15 | 17/17 |
| Deliberately wrong dialogue state | 1/15 | 0/17 |
| Unknown, open response | 2/15 | 4/17 |

The first column checks six acknowledgments, hesitation, doctor and date
fragments, partial and corrected digits, a symptom, colloquial Bengali
and two mixed-language examples. The second checks four repair markers
for each of doctor, date, time and number, plus linked symptoms. Require
waits beyond 850 and 1450 ms at the internal pauses and closure within
3000 ms at the end. A wrong confirmation state led to 500 ms waits on
uncompleted replies. A wrong phone state prolonged acknowledgments to
2400 ms. The prompts and timing targets were written for G. These
fixtures exercise the shared policy in isolation with hypothetical
scores. They are neither recordings nor an unbiased language benchmark.
Natural hesitation, repairs, regional speech and code-switching under
competition still need marked human microphone trials.

The extra context and role control run took 102.05 s. On the three actual
short recordings I4 with explicit confirmation and I4 with an inferred
Bengali confirmation question gave identical delays of 462/532/1556 ms.
Unknown context gave 630/732/1556 ms and a wrong phone slot gave
2330/2432/2356 ms. Every mode retained two text cards and one empty event.
The expected reply state here is an experimental input. No one has
verified that these recordings are semantically yes/no answers.

A second run on just the same two opening recordings retained the first
failure reason. Both unguided and simulated guided attempts failed the
within-answer consistency check on the first reply. Clean acoustic tiles
did not ensure consistent identity evidence. This happened before
the role decision. The experiment tests a guidance flag on unchanged
speech. It cannot establish whether asking two questions changes how
a real caller speaks. No enrollment threshold was relaxed.

## Recommendation

Keep H3 (I0) with independently confirmed references as the comparison
standard. Use I4 for manual triage on retained replays. It deprioritized
one known mixed burst but did not improve the waveform, repair an empty
event or remove background words. There is no evidence to promote I2's
trimming or I3's automatic reference. A candidate needs independent,
marked comparisons for audibility, caller omissions, unwanted words
and timing before it can supersede H3. No configuration is approved
for assistant delivery. Stop at Phase 7B.


## Regression and browser checks

414 Python tests passed, including 16 Phase 7B cases. Node worklet clock,
drain and discontinuity checks and syntax checks for all four lab scripts
passed. A local Edge test with an isolated profile, simulated microphone
and fictional speech captured 74 packets. Each of I0–I4 replayed identical
ordered packet hashes and retained the human marker and two held cards.
The test checked extracted playback on the confirmed paths, the Bengali
question mode, ratings UI with a mocked save, discard and narrow layout.
The guided I3 fixture formed two acoustic candidates and activated
extraction with role explicitly unverified. There was no further test
utterance to evaluate that reference.

| Synthetic UI replay | Two card delivery times after VAD, sorted ms | Last boundary silence ms |
|---|---:|---:|
| I0 | 1760, 2414 | 700 |
| I1 | 1494, 2419 | 700 |
| I2 | 1565, 2466 | 700 |
| I3 | 2018, 3375 | 700 |
| I4 | 1690, 2442 | 1000 |

These are browser receipt measurements with packet and compute delay.
I4 deliberately used a different inferred date context for this UI check.
Use the matched main replay for comparisons. No patient microphone,
external service or live assistant was involved in the browser test.
