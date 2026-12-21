# Phase 7A · Integrated speaker and endpoint results

**Keep production unchanged.** No H arm demonstrated dependable target
isolation and conversational timing together. See [architecture, audit and
microphone procedure](phase7a.md). All results below are development
diagnostics. A text event is not proof of correct words or correct identity.

## Paired main timeline

The existing Phase 5A selector loaded 12 reviewed development WAV sources
in total. Eight distinct clips entered the core replays and a ninth entered
the whole-probe sensitivity checks. The primary synthetic sequence uses five, including
two designated reference clips, a later caller clip and two control voices
with reviewed different-speaker comparisons. The third-source check
requires the control pair as well as both comparisons with the caller.
One main caller and repeated probes cannot establish population performance.
The 4 s gaps and repeated trials are experimental. They do not recover
missing telephone timing.

Sessions receive identical 8 kHz sources converted once by the existing
16 kHz reader. The 71.03 s sequence has four seconds of artificial trailing
silence per case. Two successive ordinary caller clips supply independently
reviewed prior enrollment intervals. A disjoint 1.84 s caller clip then
appears alone and in mixtures. The 6.16 s competing voice is also presented
alone. Mixtures use equal whole-window power and common peak protection.
The continuation case adds the competing voice over the caller and beyond
the caller's end. Resumption repeats the caller after a 1450 ms internal
pause under ongoing competition. The 720 ms test is a controlled crop
with a competitor. The three-source mixture balances two interferers and
then their sum against the target. These are synthetic timing and source
conditions, not naturally continuous calls, a real family, a video, a
confirmed correction or an independently transcribed word panel.

| Measure | H0 | H1 | H2 | H3 | H4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference clips with provisional text /2 | 2 | 2 | 2 | 2 | 2 |
| Dual anchor pair formed | n/a | yes | yes | yes | yes |
| Clean caller with text /1 | 1 | 1 | 1 | 1 | 1 |
| Background-only input reached ASR /1 | 1 | 1 | 1 | 1 | 1 |
| Background-only cards with words | 1 | 1 | 1 | 1 | 1 |
| Mixed crop with text /1 | 1 | 1 | 1 | 1 | 1 |
| Three-source case with text /1 | 1 | 1 | 1 | 1 | 0 |
| Empty automatic events | 0 | 0 | 0 | 0 | 1 |
| Premature cuts in six caller tests | 0 | 0 | 0 | 0 | 2 |
| Caller tests with no post-end cut | 0 | 0 | 0 | 0 | 1 |
| Resumption fragmented inside pause | 0 | 0 | 0 | 0 | 1 |
| Additional cut following caller under continuing background | 0 | 0 | 0 | 0 | 1 |
| Caller tests with first post-end cut later than 2 s | 1 | 1 | 2 | 2 | 1 |
| Automatic approvals, including background | 0 | 0 | 0 | 0 | 0 |

Count automatic events on the original sample clock, excluding manual stops.
A caller window extends through the known end of the caller source, including
the internal gap for resumption. Early means before that constructed end.
Late above 2 s is a descriptive flag, not a policy setting. A background-only
cut is a false patient event in every arm. The six caller probes had no
observed merge into the next trial across the long synthetic separators.
The missing post-end H4 cut was an early close, not a merged request.

### First post-caller endpoint lag in milliseconds

| Case | H0 | H1 | H2 | H3 | H4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 710 | 710 | 718 | 718 | 710 |
| Simultaneous | 774 | 774 | 750 | 750 | early by 218 |
| Background continues | 5873 | 5873 | 4286 | 4286 | 470 + extra cut |
| Caller resumes | 972 | 972 | 1880 | 2670 | 4268 after a split |
| Mixed crop | 566 | 566 | 3263 | 574 | 562 |
| Three voices | 710 | 710 | 715 | 526 | 1546 empty |

H1 is post-boundary evidence and cannot fix raw timing. H2 and H3 both
tracked competition well beyond the caller end. The last VAD offsets
for the continuing case were 739328 in H0/H1 and 739456 in H2/H3.
The shorter lag results largely from a different G wait (2295 versus
700 ms). The raw H2 clock also shifted with extractor packet release.
Do not attribute the entire change to isolation. In H3, weak completion
after resumption selected 2390 ms. H2's adaptive hold on the crop selected 3421 ms.

H4 vetoed 11 of 50 blocks, retained 38 uncertain blocks and classified
one as presence only. Its apparent fast continuation cut at sample 689600
was followed by a false event at 772608. The resumption split occurred
at 853440, then a 3260 ms fallback delayed the next cut. Coarse vetoes
can remove the target when the dominant voice differs. Nonmatches in
mixtures are unsafe evidence of caller absence. The three-source case
lost almost all power and produced an empty card.

### Signal diagnostics

| Measure in dB | H2/H3 | H4 |
| --- | ---: | ---: |
| Clean caller output/input power | −11.21 | −11.21 |
| Clean caller SI-SDR | −8.70 | −8.70 |
| Background-only output/input power | −1.94 | −8.90 |
| Two-source SI-SDR improvement | +3.67 | +6.20 |
| Background continues, SI-SDR improvement | +2.49 | +13.70 |
| Caller resumes, SI-SDR improvement | +4.74 | −0.32 |
| Mixed crop SI-SDR improvement | −12.43 | −12.43 |
| Three-source SI-SDR improvement | +1.84 | −37.62 |

H0/H1 use raw PCM with zero change. H2/H3 measure emitted VoxLock output.
H4 includes its block mask. Clean SI-SDR uses the unmodified caller as
reference. Improvement applies only to mixtures. Silence after a target
can favor a mask on SI-SDR despite incorrect endpoints. Silero detected
activity and a nonempty card on the short mixed crop in all arms. The
strong negative SI-SDR change makes caller-word preservation uncertain.
A clean caller still produced text despite attenuation. There is no
independent word reference to quantify clean recognition loss from blocking
raw rereads. Background-only energy plus decoded words demonstrates an
unwanted response. Without listening labels one cannot separate actual
background words from extractor artifacts or decoder errors in a mixture.

### Actual sample provenance

VoxLock activated at 125440 (7.840 s) in H2–H4, after the first designated
standalone sample. The second anchor arrived later. Each full stream balanced
after flush. Maximum observed pending input was 30 ms in H2/H3 and 1280 ms
in H4. No matched_original restoration was enabled. Example background-only
CTC ranges from the local trace, with exclusive right edges, include
[417840,485328) raw in H0/H1, [417968,485456) raw in the H2 timing shadow
and [417904,439312) in its VoxLock reread, [417456,485456) extracted in H3
and [471600,485328) attributed in H4. These are actual decoder inputs,
not proof of sole-speaker content. H2's reread starts from a fresh decoder.
A different result can also reflect its context reset.

## Main timeline performance

Wall times are single-pass CPU-host diagnostics. CPU at 100% represents
one logical core. MiB is maximum sampled process working set. Active RTF
sums feed work divided by audio duration. Paced RTF includes scheduling
and drain. Session construction precedes timing. Delays are p50/p95 ms.
Queue measures overdue packet starts, decision covers work since that feed
started, finalization ends at G stream advance, and delivery is wall time
from scheduled Silero offset to a card with text. H2 secondary recognition
and turn verification are included in delivery but outside G finalization.

| Arm | CPU % | MiB | Active / paced RTF | Queue | Decision | Finalization | Text delivery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H0 | 232 | 2792 | .422 / 1.000 | 1/549 | 8/36 | 490/932 | 1602/2948 |
| H1 | 245 | 3016 | .492 / 1.000 | 1/1443 | 10/38 | 392/795 | 2411/4344 |
| H2 | 304 | 3253 | 2.222 / 2.261 | 3922/93354 | 3/88 | 403/1923 | 5496/95478 |
| H3 | 319 | 3197 | .865 / 1.001 | 344/3166 | 7/46 | 520/907 | 3022/5360 |
| H4 | 210 | 3236 | .725 / 1.001 | 1/2622 | 4/11 | 1/419 | 2483/5194 |

Total instrumented wall milliseconds per model on the same 71.03 s.
Silero includes display diagnostics. Precision includes Bengali proposal,
early and final reads plus Hindi precision. Timings can overlap and include
wrapper costs. H2 duplicates decoding, and its VoxLock time also varied
substantially on this shared machine. H4 processed less speech after vetoes.
Lower work here cannot be interpreted as an improvement in architecture.

| Arm | Silero | SraVaani encoder | CTC | Precision | Smart Turn | ECAPA | WeSpeaker | Pyannote | VoxLock push/flush |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| H0 | 5752 | 17380 | 356 | 16120 | 884 | — | — | — | — |
| H1 | 5566 | 17038 | 405 | 16808 | 822 | 3074 | 1468 | 1282 | — |
| H2 | 12927 | 42787 | 788 | 34833 | 4169 | 9329 | 3486 | 3175 | 65982 |
| H3 | 5395 | 16733 | 401 | 18472 | 1582 | 3416 | 1703 | 1469 | 24762 |
| H4 | 2464 | 9899 | 220 | 7474 | 612 | 5540 | 2622 | 2115 | 26144 |


## Opening uncertainty and real short replies

All four scenarios completed on each arm in 667.77 s including startup.
The main case used open reply context. Supplementary background-first
and mixed-first scenarios had no supplied role. Each had a separate
later caller clip after a four-second inserted gap. All arms produced
one provisional card with words at each opening and another on the
later clip. Zero anchors formed and no extractor activated in these
untrusted sessions. This protects against assuming the opening voice
is the caller. It does not demonstrate automatic role recognition.

The three separate reviewed short clips (0.55, 0.41 and 0.62 s) were
played with four-second gaps in confirmation context. They are from
different call groups with no independent continuous three-second
reference in this test. All arms detected activity on 3/3, cut 3/3
in their designated windows, and produced text on 2/3. Post-source
lags were 462, 532 and 1556 ms. The third was empty even in H0.
No short reply was authorized. No post-extraction claim is possible
for these three. The separate 720 ms mixed crop is a duration stress
test with established anchors, not a labeled Bengali acknowledgment.
The six exact phrases and date repair under competing speech still
require human review. The real YouTube and family conditions also remain
untested. No WER, speaker accuracy or word leakage rates are inferred.

## Verification and reference sensitivity

The separate control script took 60.62 s after imports. Five of six
enrollment tiles qualified. One tile from a reviewed patient-side clip
had 74.55% hard overlap and was excluded. The remaining disjoint clean
tile gave a consistent second anchor. A review of caller identity does
not certify each frame as solo. Thus false overlap is plausible but
unconfirmed. A known two-source mixture also received zero hard overlap
on a whole probe. A low overlap estimate cannot establish purity.

For H1 the clean caller had a 352 ms tile below the 440 ms minimum and
a matching 608 ms tile. Only 63.33% of voiced samples qualified. The
other speaker had 100% coverage with three conflicting probes. The
two-speaker mixture had one 384 ms short tile and a conflicting 608 ms
tile. The crop's 448 ms tile failed clean criteria with zero reported
hard overlap. The full-turn presence rule did not accept the clean caller
or the other speaker in any guarded arm. Across the six designated
post-reference caller cases and one background-only case, all guarded
cards remained held. H0 does not run identity checks. Zero delivery is
by design and does not demonstrate protection suitable for production.

Whole-probe checks separately used two later disjoint patient recordings,
one confirmed control and one mixture. With identical anchors, the trained
dual model matched both patient recordings and neither the control nor
the mixture. Each single encoder matched just one patient and neither
negative using the old development negative maxima. Removing Pyannote
slot selection for this diagnostic left the four dual outcomes unchanged.
The second caller's minimum ECAPA and WeSpeaker cosines were .222 and
.145, compared with .073 and .200 for the control. These scores illustrate
within-caller variation. They cannot justify dropping an encoder, removing
overlap checks or changing thresholds. Some controls contributed to the
earlier negative maxima, precluding an independent accuracy estimate.

Each extractor sensitivity trial starts a separate original stream, with
the same 1.84 s caller and a disjoint competing segment. The contaminated
three-second reference mixes the clean enrollment window and the end of
the competing clip at 0 dB. The quiet reference scales amplitude by 0.1.

| Reference | Caller gain dB | Other gain dB | Mixture SI-SDR change dB | Background projection dB |
| --- | ---: | ---: | ---: | ---: |
| Clean | −11.12 | −3.32 | +4.57 | −8.74 |
| Quiet | −11.12 | −3.33 | +4.55 | −8.73 |
| Contaminated | −11.23 | +0.35 | −2.18 | −1.74 |

The background projection uses both known mixture components in least
squares. Each solo run preserved at least one percent of input power
in 23040 of 29440 samples counted by 20 ms blocks, including nonspeech.
That is a signal diagnostic only. Scaling the reference changed little.
Contamination reversed the mixture benefit. Independent restarts and the
persistent main stream have different input history. These numbers cannot
isolate a recurrent-state effect.

**Recommendation.** Keep G for endpoint development, H1 as the raw timing
control and H3 for listening comparisons. Retain H2 as a provenance
diagnostic only. Reject H4 as an integration candidate. Confirm actual
target and competing words on matched fictional takes before considering
any further optimization. No architecture is authorized for deployment.
