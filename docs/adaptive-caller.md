# Automatic caller learning • engineering evaluation

Experimental branch only. Keep out of production until the release gates pass.

## Using the ASR service

Run `python run_live_test.py --port 18271` from the ASR checkout with its local
models. Open [the microphone](http://127.0.0.1:18271/#microphone). Choose
**Filter other voices**, **General question**, and leave language tracking on.
There is no setup phrase. Speech recognition starts with the first packet.
Opening captions and weak matches are provisional. They can include someone
else and never get a dialogue receipt. **Conversation preview** can answer
only when the server has a verified final turn. Earlier captions are not sent
retroactively. The old explicit enrollment experiment requires `--target-only`
or `SRAVAANI_TARGET_ONLY=on` and is separate from the default player.

The ASR worker is a different process. Set `SRAVAANI_ADAPTIVE_CALLER=on`,
leave `SRAVAANI_TARGET_ONLY` unset, then run `python voicebot_worker.py --port 18274`.
For a controlled test, the existing gateway must use its primary speaker guard
and direct ASR requests to that worker. It must supply a unique call UUID.
The live gateway settings and code were not changed. Adaptive mode disables
unfiltered /transcribe retries. It only accepts /stream calls with a call ID.
Check /health before starting. A call retains its identity for up to ten
minutes of inactivity, with bounded process-local storage. Use a fresh UUID
for every call and keep the same channel layout. No profiles are written to disk.

## Implementation and failure analysis

- `run_live_test.main`, `build_page`, `mic.js`, `dialogue.js` and
  `live_server.Engine` replace mandatory startup enrollment in the default
  player. Server-issued single-use receipts bind assistant input to verified
  words. A caller who only says one word can get a caption with no assistant
  answer. Independent voice evidence is still missing in this case.
- `AdaptiveGate`, `SegmentGate.feed/resolve`, `SpeakerGuard` and
  `TurnStream.feed` run the first check asynchronously. They preserve a small
  onset margin, normally limit probe spans to 1.5 seconds, drain completed probes once
  200 ms of subsequent audio arrives and reselect evidence at the endpoint.
  This addresses lost onsets, fragmented comparisons, timeouts and late turns.
  After confirmation, microphone probes of 200–319 ms require a strong match to both samples. A clean empty decode can
  corroborate an anchor without authorizing a transcript. The first consistent
  pair is frozen. A bystander speaking first can seed the wrong identity.
  Caller verification here is acoustic consistency, not authentication.
- `AdaptiveGate.note_clean/recover`, `TargetGate.analyze/extract` and
  `speaker_tracks.track` avoid waveform extraction for clean matches.
  Strong, disjoint confirmed clips can initialize a three-second VoxLock
  reference in the background. Suspected overlap requires an available
  reference and post-extraction agreement. No original mixture is restored
  after failed extraction. The mask skips cached and recent context frames,
  checks frame count and uses 80 ms activity bins. The immutable caller cache
  and bounded FIFO are a custom adapter. It does not reproduce NeMo's entire
  streaming cache policy. Very short overlaps, inaccurate slot assignments,
  unflagged mixtures, missing clean context and model errors can still drop
  words or let another speaker through. A mask is not word-level attribution.
- `WorkerStreams.feed`, `verified_output` and `RenderEcho.cancel` retain
  identity across stream IDs, select the declared caller channel, remove an
  estimated delayed copy of the render track and gate interruptions. A mono
  stream needs an aligned /playback-reference during playback. Unreferenced
  playback is muted. The existing gateway TurnStreamClient sends mono audio,
  so dual-channel and aligned reference tests also use direct worker requests.
  The canceller estimates a single delay and gain over up to 200 ms. Real
  reverberation, clock drift, codecs and nonlinear speaker distortion remain
  unvalidated. Brief backchannels may not trigger interruption.

## Model comparison and calibration

[Google VoiceFilter-Lite](https://research.google/blog/improving-on-device-speech-recognition-with-voicefilter-lite/)
uses asymmetric training loss and adaptive suppression. We tested selective
waveform extraction with VoxLock. We did not train or run Google's model.
[Teams Voice Isolation](https://support.microsoft.com/en-us/teams/meetings/voice-isolation-in-microsoft-teams-calls-and-meetings)
uses a prior voice profile. Automatic learning lacks that initial guarantee.
[NVIDIA Sortformer](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)
provides multi-speaker activity. See [model setup](target-only.md) for exact ONNX
files. [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
offers regular and exclusive diarization. The local pyannote component is
segmentation only. [Deepgram](https://developers.deepgram.com/docs/diarization)
labels speakers at word level. A speaker index alone cannot identify the intended
caller. Teams and Deepgram were not queried, no audio was uploaded, and no
gated Community-1 model was obtained. There is no vendor performance ranking.

Run `python -m benchmarks.caller_calibration` using the public NOTSOFAR tree
in `.local-demo/gold-eval-2026-12-18/notsofar`. Split by person and meeting.
Development used Rachel and Ron from 32003. Evaluation used Linda and Sarah
from 32005 and John from 32183. Use the first two solo clips as references,
then score remaining clips against each anchor. Each row picks the lowest
0.01 step meeting the development false-match constraint. Multiple comparisons
reuse the same speakers and are correlated. Telephone is a 300–3400 Hz
bandpass simulation. These are diagnostic score cutoffs, not production settings.

| Profile / score | Cutoff | Dev genuine / 40 | Dev other / 40 | Eval genuine / 34 | Eval other / 68 |
|---|---:|---:|---:|---:|---:|
| Microphone ECAPA | .13 | 34 | 0 | 29 | 13 |
| Microphone WeSpeaker | .16 | 40 | 0 | 30 | 8 |
| Microphone fusion | .12 | 40 | 0 | 31 | 16 |
| Telephone ECAPA | .18 | 33 | 0 | 25 | 15 |
| Telephone WeSpeaker | .33 | 37 | 0 | 29 | 7 |
| Telephone fusion | .31 | 35 | 0 | 30 | 12 |

The development sample was too small to transfer these thresholds. Retain the
two encoders, independent corroboration and the trained telephone classifier.
The replay tests below are regression checks. They are not a new independent
clinical trial or a basis for population confidence claims.

## Decoder audit

`python -m benchmarks.decoder_audit` measured 10 English clips from the
prior five-way panel with 51 normalized reference words. The mixed CTC mask
made 32 errors (62.7% WER), an English-only mask made 30 (58.8%), and the
existing English final rescorer made 18 (35.3%). Forcing English in this
diagnostic uses known language. Real automatic routing must still detect it.
The language mask accounts for only part of the error. The previous comparison
used raw mixed CTC rather than the final player decoder. These results do not
justify replacing the multilingual model or attribute every error to isolation.


## Local endpoint results

Run `python -m benchmarks.adaptive_replay` with the public cases described
in [the earlier panel](target-only.md). This injects PCM into the real microphone
HTTP API, with five seconds of silence between clips to exceed the unfinished
thought timeout. Assign each returned turn to its last speech timestamp.
A visible turn is not necessarily verified or correct. A verified turn has an
assistant receipt. Early unverified turns do not have one.

| Session | Caller visible | Caller verified | Competing visible | First draft, input ms |
|---|---:|---:|---:|---:|
| English 32000 | 5/5 | 4/5 | 0/4 | 640 |
| English 32006 | 2/5 | 0/5 | 0/4 | 960 |
| Bengali and switches | 3/3 | 2/3 | 0/2 | 1280 |
| Hindi and switches | 3/3 | 2/3 | 0/2 | 1760 |

Overall, 13/16 caller clips displayed (3 misses), 8/16 eligible for a reply
(8 withheld), 12/12 competing clips suppressed. Three of four intended speakers
reached a confirmed state. That is a setup success proxy, not an estimate of
identity accuracy. The second English speaker's short initial sample did not
gain enough consistent support. The old explicit-reference panel produced text
on 5/10 English caller clips, including 2/4 brief. The new HTTP path displayed
7/10, including 3/4 brief, but verified only 4/10, including 1/4 brief. Different
decoder stages and enrollment procedures make this a descriptive comparison.
It does not establish improved production verification. Replaying with a
two-second gap could join an unfinished Hindi turn to the next speaker.
That risk remains for short real-world handoffs.

The microphone replay measured median / p95 / p99 HTTP packet time of
16.7 / 219.4 / 1007.7 ms (1602 requests). Accelerated clip submission through
a returned final took 2156.5 / 11879.3 / 12093.0 ms (13 observations).
These are wall-clock replay numbers including buffering, variable clip lengths
and local CPU load. The draft column is an audio clock. Neither measures
assistant synthesis or a human's perceived conversational delay.

### Controlled scenes

`python -m benchmarks.caller_scene` uses the same annotated solo source
intervals from Linda and Sarah in meeting 32005. For each caller use three
natural openings and three subsequent caller clips. Mix the latter with a
second speaker matched in RMS or twice the RMS (+6 dB). Repeated secondary
samples are synthetic. The reference is always the primary speaker. Missing
transcripts count as deletions. Word counts include substitutions and insertions.

| Condition | Clips with verified output | Errors / reference words | WER |
|---|---:|---:|---:|
| Clean | 6/6 | 15/74 | 20.3% |
| Equal power | 3/6 | 61/74 | 82.4% |
| Louder secondary | 1/6 | 67/74 | 90.5% |

Opening captions appeared on 5/6 clips, with two verified. No output appeared
on six secondary-only clips, six recorded noise trials or two synthesized
chord trials. These are repeated fixtures. A chord is not representative music.
No word-level source attribution was available to prove absence of leakage.
The two speakers and scenes overlap the score audit. Closely matched timbres,
individual names, numbers and yes/no responses require a larger labeled set.
The old overlap benchmark scored 88.2% WER on a different mixture. Comparing
it directly with these percentages would be misleading.

An additional controlled check, `python -m benchmarks.extraction_audit`,
uses the same six pairs, a gold three-second enrollment, no masking or
post-verification, and identical mixed CTC decoding. Raw versus VoxLock errors
were 21 vs 20 clean, 60 vs 69 at equal power and 72 vs 79 with louder
interference, all per 74 reference words. This shows an extraction regression
under overlap even with a known caller. It does not distinguish distortion
from residual secondary speech. The service uses conditional extraction and
an independent verification check. The results do not support always applying
VoxLock. During a separate 1.5-second Sortformer check, all 24,000 samples
of an unrelated voice were marked active in the target slot. Verification
correctly blocked them. Tracking by itself cannot authorize a speaker.

### Gateway

Install httpx 0.28.1 for the integration test. Put the existing voice agent's
`src` directory on PYTHONPATH and run `python -m benchmarks.gateway_replay`
against the isolated adaptive worker. The script imports the existing
TurnStreamClient without writing to that repository. Replay has 160 ms
packets with a fixed one-second trailing silence.

The initial implementation returned no verified replies in the seven-clip
mono simulation. After onset padding, learning independent of successful text
decoding, and preserving the opening probe across stream IDs, 4/5 genuine
clips reached the client, including both short replies. The first remained
provisional. Both other-speaker clips were rejected. The previous explicit
telephone experiment kept 2/5 and rejected 4/4 on a different packet schedule.
Paced start-to-final times including speech, silence and HTTP were
2750 / 6393 / 7416 ms (median / p95 / p99, seven trials).
The separate stereo HTTP test produced a verified interruption on one long
caller reply and missed one short reply. Neither the competing speaker nor
the echo-only trial generated an interruption or text. Playback here used an
artificial agent mix. No live call, real network audio, production gateway
settings, patient data or physical office microphone were used.

## Release decision

Do not merge or deploy. Primary retention, verified short replies, enrollment,
overlap recognition and latency remain inadequate. Observing zero false
outputs in these small sets cannot validate 99% secondary rejection or a
background false transcript rate below 1%. A live gateway with synchronized
render tracks, independent multi-speaker calls and human word-source labels
is needed to evaluate deployment. The ASR CI workflow checks Python syntax,
JavaScript syntax and model-independent speaker tests. Model-backed replay is
a separate local step. No recordings, model files or enrollment data belong
in the commit.

## Follow-up on missing words

Run `python -m benchmarks.word_retention` with the same public fixtures.
This diagnostic sets two known anchors before each clip, bypasses initial
enrollment, then streams 160 ms packets. It uses mixed CTC without final
rescoring and includes rejected clips as deletions. The same fixtures informed
the adjustments, so these are development results. They are separate from
the earlier full-session HTTP results.

| Measure | Previous 6a91986 | Revised |
|---|---:|---:|
| English edit errors, 14 clips and 127 reference words | 51 (40.2%) | 41 (32.3%) |
| Other-speaker clips with any nonzero audio past the gate | 1/12 | 0/12 |
| Bengali reader 647, above-threshold audio retained | 5127/5138 ms | 5127/5138 ms |
| Hindi reader 384, above-threshold audio retained | 4267/6222 ms | 4267/6222 ms |

Audio counts use absolute PCM magnitude above 100. They do not measure
word accuracy. The two Indic clips showed no retention improvement.
Later microphone probes may wait up to 150 ms for the worker and have
a two-second verification deadline. Busy CPUs can still miss words.
Context from an accepted fragment may restore a missed speech onset, but
the next voice check sees only fresh samples. A natural ending within
320 ms of the usual cutoff can stay with the current probe. The two
reference vectors also support a combined comparison on longer speech.
A recently rejected voice can veto a transient match during continuous
speech. It cannot grant one.

Turn details lists candidate intervals muted within a completed turn.
Intervals never detected as speech, words lost by the decoder and fully
filtered turns may not appear there. The diagnostic does not store audio.

The initial cold HTTP replay displayed a competing voice as provisional
text after the opening clip. It was not eligible for assistant delivery.
The same sequence passed on retry. The launcher now runs a synthetic
one-second probe on the speaker worker before reporting readiness and
the adaptive microphone opening check shares the two-second deadline.
The first transcript still does not wait for that check.
On the fresh server after warm-up, both competing clips were filtered,
the first short reply was provisional, and two caller replies were verified.
The first draft appeared at 640 ms of input audio. One replay does not
establish reliability under office noise or during real overlapping speech.

### Continued captions during learning

A tentative opening sample could remain the sole comparison for every
later phrase. For wideband microphone sessions the gate now retains up to
three clean supporting samples from distinct replies that also match the
opening. A strong supplementary match with weak positive opening evidence
can keep a local caption provisional. It cannot confirm the caller on its
own. Confirmation through this path requires a separate reply matching
both the opening and a supporting sample, including a strong match to the
latter. Filtered audio can produce no turn at all, so the microphone also
shows a short timestamped notice while it keeps listening.

Run `python -m benchmarks.adaptive_replay --port 18272 --long-bengali`
with the local Kathbath fixtures. The ten-clip sequence repeats three
caller recordings (647) across eight positions and inserts two competing
recordings (834) at positions four and eight. In the local replay all
eight caller positions produced turns and neither competing position did.
The first draft appeared at 1.28 seconds of input. Confirmation occurred
on the second caller reply. Synthetic vector tests separately cover a
prolonged provisional state and recovery using a third reply. This is a
continuity regression check with pauses, not an independent office-noise
accuracy estimate or a word-level Bengali evaluation.

### Opening voice and continuing learning

The adaptive microphone starts decoding immediately. The first usable
speech region can supply an opening voice sample from 200 ms onward.
The opening transcript is provisional. A sample shorter than 320 ms
needs corroboration from two further replies before verification.
A mixed, missing or unusable first sample cannot reliably identify the
caller. Language selection does not change the speaker reference.

After confirmation, keep the opening and confirmation vectors fixed.
Store up to six recent examples, one per verified reply with strong
support from both references and clean activity. The speaker metadata
reports the current count as learned_examples. A strong opening match
or agreement with the opening plus two trusted examples can restore a
caption when the usual comparison fails. Such replies remain provisional,
cannot authorize assistant actions and cannot train the voice profile.
The microphone-only changes use the existing ECAPA and WeSpeaker models.

Run python -m benchmarks.adaptive_replay --port 18272 --interruptions
with the local Kathbath fixtures. The replay uses two different competing
speakers and a mixture of their voices, separated by 1.2-second gaps.
It checks for nonempty caller turns and missing background turns. It
does not measure word accuracy or simultaneous caller and crowd speech.

### Captions immediately after confirmation

Right after the second reply, the gate switches from one provisional
reference to two confirmed references. The example bank cannot help
until it has two trusted later replies. A weak confirmation sample can
therefore silence a phrase that matched the original voice. The new
caption path scores the normalized sum of the original embeddings and
the sum of the secondary embeddings separately. It requires evidence
from both references, prioritizes the opening speaker and leaves existing
overlap, playback, training and assistant permission checks in place.
Rejected comparisons now populate the existing microphone score display.

The averaging baseline discussed by Mingote et al. (Interspeech 2020,
https://www.isca-archive.org/interspeech_2020/mingote20_interspeech.pdf)
motivated this comparison. The thresholds here are local heuristics.

Run python -m benchmarks.post_confirmation with the development fixtures.
Six speakers, two fixed enrollment clips per speaker, 72 subsequent
non-overlapping 0.5 to 1 second probes, each compared against all six
identities. Relative to 2bd4278, caller rejection fell from 16/72 to
11/72. Other-speaker acceptance stayed at 4/360. Five recovered samples
were caption-only. Mean scoring time was 0.028 ms versus 0.022 ms,
excluding model inference, audio buffering and transcription. This panel
was used for tuning and cannot establish generalization to an office.

### Three people beside one microphone

Run python -m benchmarks.side_by_side for a speaker-gate audit, then
repeat with --port 18272 for a full microphone replay. The simulator
uses three different Kathbath speakers (647, 384, 834) normalized to
equal RMS with small source-specific reflections. The labels left and
right identify the two neighbors in the script. The mono microphone has
no directional information. The gate audit rotates the primary role and
uses each voice's third recording for evaluation. It repeats caller probes
to check recovery. The HTTP test uses 647 as the caller and checks final
transcripts. The fixtures are local development data.

In the original replay the second left-side interruption generated a
verified transcript. The previous rejected span ended 228 ms earlier,
outside the 200 ms comparison window. The new gate checks through 450 ms
without waiting for future audio. For ambiguous spans it also compares
against up to 24 clearly mismatching voice vectors from the previous 30
seconds of input. These vectors stay separate from the caller examples.
This is a single-channel rejection test. Simultaneous speech may be
suppressed completely, including the caller.

Compared with ff25d83, solo bystander passes fell from 4/46 to 0/46
and two-neighbor passes from 2/22 to 0/22. Solo caller retention stayed
at 18/23 both initially and on repeat. All three talking together gave
0/21 passes versus 1/21 before, with no evidence of isolated caller
words. HTTP final transcripts covered 4/4 solo caller clips, 0/5
bystander-only clips (previously 1/5), and 0/1 three-way clip.
The broader post_confirmation development test showed a tradeoff.
Other-speaker matches fell from 4/360 to 2/360 and caller retention
fell from 61/72 to 58/72. Neither test establishes production accuracy.

### Overlap follow-up

Run python -m benchmarks.side_by_side --audit. This offline diagnostic
rotates the caller, uses the first three seconds of a different recording
as the clean reference, and evaluates the extractor before speaker checks.
Changes in scale-invariant signal-to-distortion ratio relative to each
unprocessed three-person mixture were -5.72, +4.31 and -4.83 dB. Priming
the recurrent state with the reference changed those results to -3.24,
+2.46 and -1.85 dB. With the caller absent the standard extractor retained
75 to 86 percent of input RMS. These are three controlled examples.
Recurrent priming alone cannot justify accepting the output.

The adaptive microphone now stages up to six confirmation fragments.
Only clean evidence actually used in a successful confirmation can
contribute to the extraction reference. If extraction fails on a partial
overlap, the gate independently checks the longest detected solo span
outside the overlap against both references and the opening voice. Only
the verified interval goes to recognition. A simultaneous mixture without
a verified target remains suppressed. The HTTP replay reports this case
separately and does not count silence as successful extraction.

The pooled caption check now ignores dissimilar competing examples.
Caller retention rose from 58 to 59 of 72 on post_confirmation, with
2/360 other-speaker matches in both versions. A looser ECAPA exception
yielded 60/72 but 3/360 and was discarded. The three-person HTTP test
still kept all four solo caller turns and no bystander-only turns, but
lost the simultaneous caller. These remain development results.

Design references include [VoiceFilter-Lite](https://arxiv.org/abs/2009.04323)
for selective suppression and [target-absent evaluation](https://arxiv.org/abs/2204.04811)
for independent voice checks. Neither paper's trained model ran here.

## Progressive microphone profile

The first reply streams immediately. The first eligible speech region
anchors the comparison. While that turn continues, up to three more
non-overlapping clean windows of 0.5–1.5 seconds can supplement it if
both models support the opening voice strongly. These examples and
supporting replies form a normalized profile for recovering provisional
captions. A recovered fragment alone cannot confirm the voice, train
the verified profile or authorize an action. Confirmation still requires
an independent reply. Later verified replies supply up to six examples.

The microphone dashboard shows the latest scored fragment, its filter
outcome and audio time. Turn details show per-fragment ECAPA, WeSpeaker
and combined cosine scores against the original sample. The combined
score weights the encoders 40% and 60%. These are similarities, not
probabilities. The first sample has no prior comparison.

Run `python -m benchmarks.opening_profile` with the local three-speaker
Kathbath recordings. Rotating the opening phrase and speaker yielded
71/82 eligible caller fragment matches with a single sample and 74/82
with pooling. Both admitted 7/164 other-speaker fragments at the
provisional stage. These correlated development comparisons were used
to tune the rule and do not establish accuracy for new speakers.

The HTTP side-by-side replay collected two extra opening examples,
confirmed on the second reply, kept four solo caller clips and produced
no final transcripts for five bystander-only clips. The 3.90 s simultaneous
clip produced a two-word provisional caption at 9.433 s from onset.
Only one word matched the earlier solo transcript. Overlap accuracy and
latency remain unsuitable for production.
