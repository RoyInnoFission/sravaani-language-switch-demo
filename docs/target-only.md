# Enrolled caller experiment

The strict experiment is opt-in. It misses genuine speech and has no demonstrated
overlap WER gain yet. Keep it out of patient-facing use.

## Local microphone

Run `python run_live_test.py --target-only --port 18271` from this checkout with
the existing player dependencies, ASR models, ECAPA, WeSpeaker, pyannote
segmentation, VoxLock and the two tracking ONNX files installed. Open
[the microphone](http://127.0.0.1:18271/#microphone). Keep **Filter other voices**,
**General question** and language tracking on. Use headphones for Conversation
preview, which also needs the existing local reply server. No cloud model is required.

Select Start microphone and have only the designated caller speak naturally for
seven seconds. Wait for **Ready**. The setup is discarded from the transcript.
A new microphone session requires fresh setup. An unrelated person speaking alone
during setup could still be enrolled. The operator must control that interval.
There is no identity authentication or replay protection for acoustic recordings.

The browser requests echo cancellation and noise suppression. Packets marked as
assistant playback are muted, including simultaneous caller speech. The front end
uses source VAD to schedule work, then applies [NVIDIA Streaming Sortformer](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1)
through [this ONNX conversion](https://huggingface.co/ardaminsin/diar_streaming_sortformer_4spk-v2.1-onnx).
Review the upstream NVIDIA Open Model License and conversion terms. Place
`mel.onnx` and `step.onnx` under `.local-demo/sortformer-test` or set
`SRAVAANI_SORTFORMER_DIR`. The adapter checks both hashes before loading.
It uses custom bounded context with fixed caller memory and recent speech frames.
Other speaker IDs are approximate clusters and cannot replace the caller.

At least three seconds of single-speaker speech are required. Independent
enrollment windows must agree. The caller mask guides which VoxLock output frames
survive. ECAPA and WeSpeaker check the separated result before caller VAD and
SraVaani. Failed, late or unsupported spans become silence. A final check binds
the approved transcript to a single-use local reply receipt valid for two minutes.
The microphone path disables the provisional first-reply and parallel raw-ASR modes.

The [VoiceFilter-Lite paper](https://research.google/pubs/voicefilter-lite-streaming-targeted-voice-separation-for-on-device-speech-recognition/)
informed the target-conditioned extraction experiment. The executable model here
is VoxLock. No Google weights or gated pyannote Community-1 weights are bundled.

## ASR telephone worker

Set `SRAVAANI_TARGET_ONLY=on` before starting `voicebot_worker.py` to enable the
separate trained telephone scorer. Existing gateway clients would need to supply
setup before using this mode. No gateway change is included. Submit one authorized
POST to `/stream?id=<uuid>&call=<call-uuid>&seq=0&enroll=1&channel_layout=caller_left`
with 3–8 seconds of 16 kHz signed little-endian PCM. Use interleaved stereo with
`caller_left` or `caller_right` when available. Use `mono` only for a single track.
Supply the same call and layout on normal stream packets beginning at sequence zero,
without the enrollment flag. Only one capture may be active for each call. Use a
fresh call UUID per caller. Inactive profiles expire on access after ten minutes.
The unfiltered /transcribe route is disabled in strict mode. The browser uses
wideband thresholds. Separate scoring does not establish field calibration.

## Reproduction and interpretation

Run `python -m unittest discover` and `python -m benchmarks.target_panel`.
The latter needs the local public NOTSOFAR cases under
`.local-demo/gold-eval-2026-12-18` and Kathbath WAVs and references under
`.local-demo/multispeaker-holdout`. Raw audio and speaker profiles stay out of Git.
These small diagnostic sets include reused speakers. Do not train on them or
interpret zero observed errors as a population error bound.

The five-way comparison mixes an unrelated speaker into the first half of each
annotated English utterance and adds up to 500 ms of that speaker before it.
C removes the known prefix from the mixture. It cannot undo simultaneous speech.
B and E replay 160 ms packets with the same verified reference. B waits for
outstanding jobs between packets. The same mixed-language CTC decoder scores all
arms. Missing words count as deletions. Timing covers front-end processing plus
CTC on the CPU per clip, excluding setup, user speaking time, final rescoring,
the reply model and audio playback. System load can affect timeouts.

| Configuration | Nonempty / 10 | Word error rate | Median / p95 ms |
|---|---:|---:|---:|
| A clean target | 10 | 62.7% | 163 / 282 |
| B previous segment filter | 3 | 88.2% | 514 / 765 |
| C known target interval | 8 | 82.4% | 126 / 223 |
| D VoxLock alone | 9 | 70.6% | 1226 / 2057 |
| E tracked and verified extraction | 4 | 88.2% | 1706 / 3202 |

A nonempty decode is a proxy for speech retention. It does not establish correct
word attribution or delivery to the assistant. On real English clips E produced
text for 3/6 ordinary caller, 2/4 short caller and 2/4 overlap clips. It produced
none for 8 unrelated clips or 18 background clips. Three of six English setup
clips passed across two of three sessions. Setup pass rate cannot establish
correct enrollment. Negative trials need many more independent speakers.


Three of four Kathbath reader setups succeeded. Across those profiles, the
front end yielded text for 2/2 Bengali, 1/1 Hindi, 2/2 Bengali-led switch and
1/1 Hindi-led switch clips. Other-speaker outputs were 0/14, 0/4, 0/7 and 0/2
respectively. Fixtures were reused against different profiles. Language labels
are from the reference annotations. These counts do not measure switch accuracy.

In a separate HTTP replay with one designated English caller, the microphone
server returned verified turns for two ordinary and one brief reply. Neither of
two other-speaker clips produced a turn. One approved turn reached the local
assistant and replaying the same receipt returned HTTP 403. Parts of speech
were still filtered. This was a packet replay without a live microphone.

Release targets remain open. Require at least 95% primary and short acceptance,
99% secondary rejection and correct enrollment, below 1% background false
transcripts, improved overlap WER and p50/p95 end-to-end timing on independently
labeled calls and office recordings before considering deployment.

## Simulated telephone check

Run `python -m benchmarks.target_phone` for the 300–3400 Hz stereo replay.
A false acceptance on the first unrelated clip prompted an additional ECAPA
and joint-score check against both anchors. After that change the ASR worker
returned text for 0/4 unrelated clips, 1/3 ordinary and 1/2 brief caller clips.
This is a development regression check using the same meeting, with the caller
on the left and a separate competing channel on the right. It does not measure
performance over a real telephone network. Independent calibration data and
evaluation remain necessary.
