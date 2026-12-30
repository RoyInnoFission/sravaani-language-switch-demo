# SraVaani — multilingual conversational ASR

[Model licenses on main (PDF)](docs/SraVaani-license-report.pdf) · Reviewed 23 December 2026 at commit f015990.

## SraVaani 1.0 · Bengali, Hindi and English

The classic microphone and telephone worker default to SraVaani 1.0.
Provision the 1.0 files in the [microphone manifest](assets/microphone-models.json).
An installed 1.5 directory alone no longer changes the default.
To select 1.5 explicitly, follow the [optional TDT setup](docs/tdt15.md).

### Isolated numbers in SraVaani 1.0

Send one spoken number to the standalone worker with
`POST /transcribe?language=bn&field=number`. Choose `bn`, `hi` or `en` and send
0.1–3 seconds of raw 16 kHz mono PCM16 little-endian audio. Use the integer
`value` and canonical `text` only when `status` is `ok`. Ask for another reading
on `uncertain` or `no_speech`. As in 1.5, zero returns `outside_range`.
Only 1–100 are accepted. All other outcomes leave `value` null and `text` empty.

The 1.0 CTC decoder uses the shared 1.5 spellings and compares two alignments
20 ms apart. For Bengali, it also searches complete number pronunciations
across scripts when the original readings are uncertain or a shorter suffix
may have won. It scores token paths against the audio, checks the strongest
competing value and silence, and vetoes explicit conflicting readings.
A strong first pass with an inconclusive second pass can trigger one extra
decode with 320 ms of leading and 400 ms of trailing silence. This adds CPU
time on difficult clips. Only canonical Bengali text leaves the number decoder.

This uses the installed 1.0 weights. Normal speech, phone digit capture, the
classic microphone, enrolled caller streams and the 1.5 model are unchanged.

| Bengali development replay | Correct | Repeat | Wrong |
| --- | ---: | ---: | ---: |
| Previous 1.0 | 60 | 40 | 0 |
| Updated 1.0 | 95 | 5 | 0 |
| 1.5 double-check | 95 | 5 | 0 |
| Updated 1.0 with changed silence boundaries | 90 | 10 | 0 |
| 1.5 double-check with changed silence boundaries | 85 | 15 | 0 |

The 100 reviewed clips come from one speaker and were reused during development.
The updated 1.0 decoder requested repeats for 18, 37, 38, 45 and 58. It accepted
no numbers from 60 conversational controls. These results do not establish
accuracy for new speakers, other languages or continuous speech.

Run `python -m unittest test_number_ctc` with the 1.0 tokenizer installed.
Controlled scores check all 303 language and value combinations. To replay
your own raw recordings named `001.wav` through `100.wav`, run
`python -m benchmarks.number_ctc PATH_TO_WAV_FOLDER` from the repository root.
Add `--boundaries` to vary leading and trailing silence or `--controls FOLDER`
to count false accepts on non-number clips. Recordings are not bundled.

### Bengali names

For a caller's name, send `endpoint_field=patient_name` or `field=caller_name`
to `/stream`. A clear Bengali introduction such as “আমার নাম সোমদীপ সেন”
also triggers review on an ordinary final turn. For standalone 16 kHz mono
PCM16, use `/transcribe?language=bn&field=patient_name` outside guarded mode.

Read `bengali_name` on the final turn or standalone response. The original
transcript stays intact. A stable reading includes `name`. When `status` is
`clarify`, ask the supplied Bengali question before recording a name.
Review uses at most two local replays for 0.2–5 seconds of audio.
A different surname, uncertain vowel or uncertain word boundary can
trigger clarification. Pronunciation matching never identifies a patient.

Open the [offline Bengali grammar explorer](tools/bengali-grammar/index.html)
to inspect Sandhi and Samasa examples. See [rules and limits](tools/bengali-grammar/README.md).

## Original workflow and lab tools

The official integration baseline is the source-timed adaptive/classic microphone
workflow. Start with the [complete ASR architecture and model inventory](docs/complete-workflow.md).
It covers Bengali, Hindi and English recognition, continuous provisional captions,
source-aligned speaker attribution, speaking-speed detection and conversational
endpointing. The classic microphone and the telephone worker share the recognition
core and adaptive caller logic.

The [Phase 9G guided-enrollment laboratory](docs/office-recovery.md) is also
included on main for Hybrid G and persistent VoxLock experiments. Launch
`python run_studio.py` to open the professional microphone interface at
port 18255 and its engineering view at port 18254. Production validation of
competing speech, caller identity and telephone latency is pending.

The official checkout also contains the Phase 1 sample ledger, acknowledged
microphone drain, and the Phase 1–9G diagnostic benchmarks and laboratory.
The endpoint laboratory includes Smart Turn, acoustic and pace comparisons
A–F and the optional Hybrid G implementation.
Start it with `python run_live_test.py --endpoint --port 18254 --open` in a
separate process when the port is available. Main retains the source-timed
classic microphone and the adaptive telephone guard as the integration
baseline. [Integration decision and evidence](docs/official-integration.md).

See [wrong-script recognition and reply-language tests](docs/SCRIPT-CONFLICTS.md) for the English, Hindi and Bengali replay results, the optional local English check and the remaining errors.

## Verified microphone startup

Use Python 3.12 from the repository root and install requirements.txt.
Provision the local files listed in [the model manifest](assets/microphone-models.json)
from the tested model bundle. Keep model weights outside Git. See the
[three-speaker setup](docs/three-speaker-models.md) and
[tracking model instructions](docs/target-only.md). For the same setup
as the tested microphone, run these commands.

```powershell
python -m unittest discover
python verify_microphone.py
python run_live_test.py --classic-mic --port 18284 --open
```

The verifier reports missing files and digest differences. Checked startup
loads the microphone models and exercises the separator before serving
requests. Check [health](http://127.0.0.1:18284/health) for
`classic=true`, `adaptive_caller=true`, `setup_required=false` and `sepformer_ready=true`.
Then open [the local microphone](http://127.0.0.1:18284/#microphone).
The local service binds to loopback. Health indicates model readiness only.
Production rollout remains blocked by overlap transcription accuracy,
caller rejection and CPU latency. Run the [three-person replay](docs/three-speaker-models.md)
on the target hardware with the test fixtures before evaluating a release.

## Voicebot integration

For an internal gateway integration test, provision the same required recognition
and speaker models, then run the adaptive PCM worker on the gateway host:

```powershell
$env:SRAVAANI_ADAPTIVE_CALLER = "on"
Remove-Item Env:SRAVAANI_TARGET_ONLY -ErrorAction SilentlyContinue
python voicebot_worker.py --port 8104
```

Set the gateway's `asr_url` to `http://127.0.0.1:8104`. Use the
[`/stream` contract](docs/adaptive-caller.md), a distinct call UUID for each
call, the declared channel layout and accepted final results for downstream
processing. The microphone UI's provisional caption features are browser
behavior. The worker retains the server-side guard and telephone profile.

## Automatic caller learning

[Implementation, measurements and limitations](docs/adaptive-caller.md) covers automatic
voice learning, verified assistant delivery and ASR gateway compatibility.
The default microphone can show provisional captions from the first word.
Only voice-matched turns are eligible for the assistant. This is an experiment.

## Caller-only microphone experiment

[Setup, limitations and two-speaker evaluation](docs/target-only.md) covers the opt-in
`--target-only` microphone and the independent ASR worker setting.

## Testing conversational pauses

Start **Open microphone test.cmd** and speak normally. The checked classic
microphone starts with provisional source-timed speech. No setup phrase is required.

Change **Expected reply** between turns. General questions target 450 ms of quiet after a clear ending, explicit yes or no answers target 200 ms, doctor names 800 ms and symptom descriptions 1,000 ms. An unfinished phrase, an uncertain ending or a slow speaker can extend these waits. **Turn details** shows the pause used. The browser mutes known playback packets. The adaptive telephone worker requires a separate agent track or aligned render reference for interruption.

The voice gateway selects the reply type from the active question. HTTP clients can pass `endpoint_context` (`faq`, `confirmation`, `doctor`, `symptoms`) and optional `endpoint_target_ms` (200–1,500) on the first `/stream` packet. Omitting the context retains the previous timing policy. For caller checks, use a stable `call` UUID across turns and a new stream ID for each turn. Set `during_playback=1` on captures that start during playback. A `verified_interruption` signal may stop playback. Only an accepted final result may go to the conversation agent.

## Earlier benchmark results

The [Bengali pause and latency report](docs/BENGALI-PAUSES.md) covers 278 real speech clips. On the held-back talk-show panel, the system kept 14 of 20 two-second continuations together, up from 6. It delivered 17 of 20 finished replies within one second, up from 2. Median delivery improved from 1.14 s to 0.75 s, while the 95th percentile rose from 1.94 s to 2.62 s. Long gaps were inserted into real speech. Production reliability remains unverified.

### Test the language JSON with a microphone

With the local ASR models installed, open **Open language JSON test.cmd** on Windows or run `python run_live_test.py --language-json --port 18258 --open`. Click **Start microphone**, allow access and pause after each sentence. The first completed turn replaces the labeled example. Select a turn to inspect or copy its JSON. Try saying “Switch to English” and then asking a question in Hindi.

This test uses the streaming decoder, includes all nearby voices and previews the model input locally. It makes no LLM call. For a model response, use **Conversation preview** with the local assistant running. That view displays the JSON sent to the model alongside its reply.

The [two-turn example](docs/json-examples/turn-language-mix.json) shows 17 Hindi, 2 Bengali and 1 English word, followed by a switch to Bengali. [See how reply preferences affect the language fields](docs/ADAPTIVE-PAUSES.md#language-handoff).

See the [workflow in simple English](docs/asr-workflow/Workflow.md), [adaptive pause design](docs/ADAPTIVE-PAUSES.md), [earlier progress report](docs/PROGRESS-2026-12-18.md) and [earlier accuracy results](docs/ACCURACY-2026-12-18.md).

The [public gold-reference evaluation](docs/GOLD-EVAL-2026-12-18.md) records 438 streaming replays, Bengali and Hindi reference-transcript tests, caller filtering, overlap, background controls and response timing. Experimental isolation worsened speaker leakage and overlap recognition on this panel. [Benchmark instructions and source provenance](benchmarks/gold_eval/README.md) explain how to reproduce the measurements. Raw evaluation audio stays local.

![ASR workflow explained in simple English](docs/asr-workflow/Workflow.png)

The project is ready for supervised testing. Reliable caller filtering and the requested accuracy targets remain unmet or unverified. The Bengali pause update passed 200 automated tests. Those tests check program behavior. See the accuracy reports for measured results, test conditions and remaining failures. The diagram's NeMo word-list check is off with the default empty list.

The [interactive diagram](docs/asr-workflow/Workflow.html) can be downloaded with its folder and opened locally. GitHub displays the HTML source rather than running this page.

After provisioning the required pretrained model files, run `python prepare_runtime_profiles.py`, then `python -m playback.smart_turn` to install the verified audio model, then follow the checked classic microphone startup above. The text and pace rules also work offline without Smart Turn in the other microphone modes. See the progress report for measured limitations.

## Doctor names and pronunciation

The user-supplied doctor list serves as an offline reference for reviewing saved
ASR and Roman Bangla outputs. `assets/doctor-names.json` contains 93 distinct
English names with inferred Bengali matching aliases and observed spelling variants.
The aliases and their matches are review aids that require confirmation.

Recognition preserves the ASR name spelling. Batch `bangla` and `raw_bangla`
contain the same decoded text, and Roman Bangla is generated directly from that
text. The live player and gateway receive the decoded transcript. Legacy
`doctor_matches` and `name_corrections` fields contain empty lists in recognition
responses. Doctor-reference matching runs separately when reviewing results.

```powershell
.\.venv\Scripts\python.exe review_doctor_reference.py batch-output/results.jsonl --output batch-output/doctor-reference-review.csv
```

The review CSV preserves the saved transcript and Roman output, identifies its
raw text source field, recomputes a reading from the raw text, and lists exact
reference alias matches. A differing saved reading is flagged for inspection.
Utterance-specific human references are needed to establish which names were
spoken and measure accuracy. The source results file is read as input.

Roman Bangla uses reviewed readings for Priyanka and observed vowel/glide losses,
including `সাড়ে → sare`, `ময়ূর → moyur` and `নিয়ে → niye`. Standalone Bengali
letters use short readings. Assamese-script ৰ and ৱ are handled within Bengali
pronunciation conversion. These reading choices can be reviewed in
`playback/roman_bangla.py`.

New batches use mode `bengali-only-roman-v3`. Create a new output folder after
updating to this processing version so earlier and newer results stay identifiable.

## Batch Roman Bangla review

`batch_roman_bangla.py` processes caller clips with Bengali decoding fixed to `bn`.
This command bypasses language identification, switch scoring and LLM routing.
It reuses the player's Roman Bangla pronunciation function, including the `নিয়ে` → `niye` correction.

```powershell
.\.venv\Scripts\python.exe batch_roman_bangla.py "D:\path\to\in" --output batch-output --limit 1000
node export_roman_review.mjs batch-output
```

To expand an existing review set, specify the desired total number of calls.
For example, increasing 506 calls to 1,006 adds 500 distinct calls with their
available second and third parts. Repeating the target does not select more calls.

```powershell
.\.venv\Scripts\python.exe extend_roman_batch.py batch-output --target-calls 1006
.\.venv\Scripts\python.exe batch_roman_bangla.py "D:\path\to\in" --output batch-output --limit 1000
node export_roman_review.mjs batch-output
```

Use the original batch command settings when resuming. Existing completed clips
are skipped. The Excel exporter preserves the corrected Bangla, corrected
pronunciation and reviewer notes by call ID and part when rebuilding the workbook.

The Excel exporter requires Node.js with `@oai/artifact-tool` available.
The batch command uses the existing Python requirements and ONNX model files.
The prepared INT8 encoder is used when it matches its source model.

Each immediate subfolder represents one call. Only filenames ending in
`__clip_0002.wav` or `__clip_0003.wav` are selected, case-insensitively.
Calls are shuffled using a reproducible seed. The limit counts audio clips.
Available second and third parts stay together, so a 1,000-clip limit can select 1,001 clips.
Use `--limit 0` for all eligible parts or `--plan-only` to inspect selection before inference.

Outputs include a private source manifest, resumable JSONL results, copies of the
selected audio under anonymous call IDs, and an Excel review workbook containing
Bangla text, Roman Bangla, durations, processing times, status and editable corrections.
Keep the workbook beside its `audio` folder when sharing it. The source manifest
contains original local filenames. Generated records and caller audio stay outside Git.
Empty and failed transcripts retain their rows for review. Long clips are decoded
in chunks of at most 20 seconds, with boundaries chosen in quieter audio.
Processing time measures offline decoding and file handling, excluding initial
model loading. Roman Bangla is derived from recognized spelling and needs listening review.

Rerun the identical batch command to resume completed checkpoints. Use a new output
folder after changing the model or pronunciation code. An exclusive `running.lock`
prevents concurrent writers. After a forced interruption, remove that lock only
after verifying its recorded process has stopped.

English is now supported in the file decoder, acoustic routing, and live microphone. The live path uses the trained three-language head in `assets/probe-hi-bn-en.npz`. The microphone detects its starting language automatically. For file decoding pass `--input en WAV` to the CLI. [Training, research, evaluation and voice-bot integration](ENGLISH_ASR.md). The historical Hindi/Bengali results below describe earlier checkpoints; the recording replay still shows those saved outputs.

A local, CPU-only player for Hindi, Bengali and English speech. The microphone shows the detected language, a changing transcript in the corresponding script, and estimated switch times. Recording mode lets you listen to 18 public Hindi/Bengali evaluation clips and compare three saved historical detector outputs. SraVaani 1.0 supplies the speech encoder, CTC head and tokenizer.

In the microphone test, **Detecting…** means speech has started and the caption language is still uncertain. With script matching enabled, the preview checks distinct audio windows before changing scripts. A strong English reading can appear immediately. An ambiguous start may need another 480 ms window or the final reading for a short reply. This check reuses the existing audio scores and does not extend the end-of-turn timer. The caption can show words in another script while the language badge and the reply stay in the established language. See [how the microphone handles short replies and phonetic text](docs/SCRIPT-CONFLICTS.md).

## Open the microphone player

On a new Windows checkout, first install the Python environment below. Download and extract the official SraVaani ONNX files for microphone inference. Recording replay needs only the Python environment and the files in this repository. [Model download](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0#onnx-export)

Double-click **Open live language player.cmd**, or run this from the repository directory.

```powershell
.\.venv\Scripts\python.exe playback/live_server.py --open
```

Press **Start microphone**, allow access in Edge or Chrome, and speak when the status says **Listening**. Recent words and boundaries can change as more audio arrives. **Stop microphone** releases the input device and finishes the transcript. Microphone audio is processed in memory on the laptop. The service listens on `127.0.0.1:17863`.

Opening the microphone tab starts loading the model. Capture uses 20 ms frames, normally sends 160 ms per request, and shortens the last packet near an endpoint. The browser requests noise suppression and echo cancellation.

In **Filter other voices**, start with two clear replies of two to three seconds each. Pause between them and wait for **Caller reference ready**. ECAPA and pyannote check identity and overlap in parallel with SraVaani. A pending check allows ordinary foreground speech through. Sustained, high-confidence overlap holds speech even when the caller is identifiable. During playback, an interruption requires a confirmed caller match and clean speaker evidence. Held turns appear in the turn list and in **ASR event output**, where `asr_metadata.speaker.status` gives the decision. `no_transcript` records an acoustic endpoint with no decoded words. **Observe speaker and overlap** shows post-turn checks alongside the live draft, and **Off · ASR baseline** streams the draft without speaker checks.

In an earlier real-time HTTP replay on one Windows CPU, the Bengali recording with a Hindi quote and recorded rain reached its final caption 3.13 s after the clip ended (previously 8.53 s). Both versions made eight word errors. The English recording with rain finished in 1.19 s (previously 7.18 s), with ten word errors compared with eight previously. The five-second rain-only control produced zero temporary language switches compared with two previously. A Hindi recording played over quieter English speech still included words from the background speaker. These were single runs using a warm model, human Kathbath and FLEURS recordings, and speech 10 dB above the background. Replay bypassed browser audio processing and the physical microphone.

The microphone estimates the language mix of each turn from recognized words in Bengali, Devanagari and Latin script. The [adaptive pause detector](docs/ADAPTIVE-PAUSES.md) uses the sound of the voice, unfinished wording, speaking pace and earlier gaps. A likely complete answer can close after 720 ms of silence, or 640 ms for a qualifying Bengali ending. Ordinary pauses start at one second. A clear request for thinking time can keep the reply open for 3.3 to 4 seconds. The gateway can use 550 ms for an expected yes/no reply and 1.5 seconds when collecting structured details such as a phone number. SraVaani prepares the candidate during the pause and revises it if speech resumes. It reserves full-span context spotting for a pause nearing an endpoint or capture stop. Longer uninterrupted speech stays one turn across internal audio buffers. The multilingual and language-conditioned CTC paths share the encoder. The language percentages describe the script of all recognized words. To change the reply language, the leading language needs at least two distinct informative words, or three for short, repetitive or mixed speech. Its lead over the next language must be at least the square root of its own distinct count. Acknowledgements and fillers still reach the conversation. An explicit request such as “speak Hindi” takes priority. An uncertain switch keeps the established language.

To prepare the low-latency CPU encoder once, run the following commands inside the ASR environment. The converter needs temporary disk space for the full-size source weights. It writes a separate, roughly 640 MB INT8 encoder under `models/sravaani_onnx/stream-int8`. Streaming loads it on the next process start. Installations without a matching conversion use the full-precision encoder. The existing classifier and CTC weights are reused.

```sh
python -m pip install onnx
python prepare_stream_encoder.py
```

The companion worker exposes automatic turn routing to the voice gateway. Run `python voicebot_worker.py --port 8104` and configure the gateway's `asr_url` to point to that local worker. Its health response advertises `automatic_turns` and advertises `primary_speaker_guard` when both speaker models are installed. The gateway then sends a call ID across turns so the reference persists. During playback, only a matching caller can produce an interruption candidate for the gateway's existing interruption rules.

To build just the standalone replay window, run `.\.venv\Scripts\python.exe playback/build.py` and open **Language switch player.html** in the repository directory.

## Results from the published version

The held-out Kathbath evaluation has 10 reference switches across six readers, plus 12 controls. Within ±0.50 s, the recording demo caught 0/10 switches, the conservative acoustic setting caught 1/10, and the sensitive setting caught 6/10. The sensitive setting produced two false switches on the controls. Two of its timely new-language spans began with the exact expected word. [Per-speaker timestamps, first words and score definitions](.local-demo/acoustic-experiment/RESULTS.md)

In a separate browser test, a recording played through a virtual microphone switched from Hindi to Bengali and back. The live detector placed the switches at 12.48 s and 19.20 s. The display changed at approximately 14.93 s and 20.38 s after capture started. These are measurements from one laptop and one test run. The microphone path shares each encoder pass between partial captions and language detection. Its decisions use 480 ms steps.

The versioned Kathbath fixtures below `.local-demo` include the 18 replay recordings, 12 development recordings, public source identifiers, and the two small trained classifier heads. The WAVs are 16 kHz mono conversions. AI4Bharat provided the source recordings and transcripts. This project added switch-time estimates, detector output and scores. [Tahir Javed et al., IndicSUPERB](https://arxiv.org/abs/2208.11761) · [Kathbath dataset card](https://huggingface.co/datasets/ai4bharat/Kathbath) · [Upstream licensing notes](https://github.com/AI4Bharat/IndicSUPERB#license) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

For optional retraining, `.\.venv\Scripts\python.exe .local-demo/acoustic-experiment/data.py --from-manifest` fetches the 180 selected fitting and development recordings from the public Vistaar archive. The original fitting and calibration code is in `.local-demo/acoustic-experiment/train.py`. Use a separate checkout for retraining because the script writes new classifier weights. The historical FLEURS, audiobook and Common Voice commands further below refer to additional files on the prepared laptop.

## Run it on the prepared laptop

Open this folder in Cursor and use its PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe demo.py --input hi .local-demo/hi-bn-hi.wav --json .local-demo/switch-demo.json
```

The first input argument is the caller's chosen starting language. Supply `hi` for Hindi, `bn` for Bengali or `en` for English. You can use your own 16 kHz mono WAV. The JSON file is UTF-8 and preserves the original scripts.

To run the five reference cases and evaluate the results, run these commands from the project root.

```powershell
.\.venv\Scripts\python.exe demo.py --input hi .local-demo/hi.wav --input bn .local-demo/bn.wav --input hi .local-demo/hi-bn.wav --input bn .local-demo/bn-hi.wav --input hi .local-demo/hi-bn-hi.wav --json .local-demo/sravaani-results.json
.\.venv\Scripts\python.exe evaluate.py .local-demo/sravaani-results.json
.\.venv\Scripts\python.exe -m unittest discover -v
```

After recreating the samples on a fresh machine, use `hi-pcm.wav` and `bn-pcm.wav` for the two single-language controls. The joined filenames are the same.

## Set up a new checkout

Tested on Windows with Python 3.12 and the CPU execution provider. Run from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download the ONNX archive linked in the authors' model card. The ZIP used for this demonstration is 1,703,737,866 bytes. Its SHA-256 is `f33333d3e87d2d56fd07793f54744652c9cc1388522bee7a1f304066ff0499b2`. Allow several GB of free disk space for the archive, extracted weights and Python libraries. [Official SraVaani model card and ONNX download](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0#onnx-export)

```powershell
New-Item -ItemType Directory -Force models | Out-Null
# Substitute the path where you downloaded the official archive.
.\.venv\Scripts\python.exe -m zipfile -e "$env:USERPROFILE\Downloads\sravaani_onnx.zip" models
.\.venv\Scripts\python.exe prepare_samples.py
.\.venv\Scripts\python.exe demo.py --input hi .local-demo/hi-bn-hi.wav
```

The default model directory is `models/sravaani_onnx`. It must contain `encoder-sravaani.onnx`, `ctc-sravaani.onnx` and `tokenizer.model`. Use `--asr-model PATH` for a different location with `demo.py`. Git ignores the base model, virtual environment and local run outputs.

## How the switch is decided

1. The router examines incoming audio in one-second steps and keeps up to three seconds of recent context. Voice activity detection ignores quiet windows. It initializes the active language from the caller's menu selection.
2. SraVaani produces unrestricted CTC emissions. The detector counts letter-bearing token pieces by script after collapsing repeats. Two consecutive qualifying votes normally confirm a change. The native detector also rechecks a strong isolated vote using overlapping 1.5-second excerpts. Two strong votes for the new language, preceded by a vote for the active language, must place the transition inside a detected pause of at least 320 ms. These vote shares measure agreement among pieces. Short, uninterrupted or ambiguous insertions can still be missed.
3. The router keeps recent PCM so it can place a confirmed switch earlier than the confirmation time. It looks for a pause before the first incoming vote. In continuous speech it estimates the transition from the centers of short windows that support the outgoing and incoming languages. It also tries this estimate first when the caller returns from a brief insertion. The energy-based cut remains a fallback. Adjacent language spans meet at the same sample. An unsupported-language span is labelled `und` and a tentative change can appear as an `unconfirmed_change` warning.
4. SraVaani transcribes each span using tokens allowed for its assigned script. If the first CTC token of an incoming span is delayed by at least half a second, the decoder can reread up to 1.5 seconds of preceding audio. It prepends words only when all their estimated token emissions fall in the initially blank portion of the new span, with a 200 ms margin before the original first token. CTC emission times approximate word locations. Long stretches can produce multiple same-language spans.

`boundary_s` and `confirmed_at_s` are offsets in the input recording. Their difference is how much later audio the detector needed to confirm the decision. They exclude CPU processing and playback time. This CLI replays files and finalizes the transcript after routing. Microphone integration and live-call latency require separate tests.

The existing Whisper language-ID backend is available for comparison using `--lid-model PATH` with a local multilingual faster-whisper checkpoint. SraVaani still produces the transcript. The default requires only the SraVaani weights and the bundled speech activity detector.

## What the fixture test measures

The two source recordings come from the Hindi and Bengali development splits of Google FLEURS (CC BY 4.0). They have different speakers. The sample builder concatenates their original audio at sample precision in three orders. It also saves each reference transcript. The detector only receives PCM and the starting language. The separate evaluator uses the labels, source durations and reference texts after transcription. [Google FLEURS dataset](https://huggingface.co/datasets/google/fleurs)

| Language | Original FLEURS file | Duration |
| --- | --- | --- |
| Hindi | `10003386135529782184.wav` | 12.240 s |
| Bengali | `10040842285215808423.wav` | 6.600 s |

Word error rate counts substitutions, insertions and deletions against whitespace-delimited reference words after NFC normalization, case folding and punctuation removal. Numerals and spelled-out numbers remain distinct. Reusing two clips in several orders tests boundary behavior. Natural switches by the same caller, shared vocabulary, noise and telephone-quality audio need separate evaluation.

## Original five-recording baseline

| Recording | Detected sequence | Known joins (s) | Estimated boundaries (s) | Decision confirmed at (s) | Word errors / reference words |
| --- | --- | --- | --- | --- | --- |
| Hindi control | hi | — | — | — | 5 / 30 |
| Bengali control | bn | — | — | — | 4 / 11 |
| Hindi then Bengali | hi → bn | 12.240 | 12.130 | 15.000 | 6 / 41 |
| Bengali then Hindi | bn → hi | 6.600 | 6.610 | 10.000 | 7 / 41 |
| Hindi, Bengali, Hindi | hi → bn → hi | 12.240, 18.840 | 12.130, 18.820 | 15.000, 22.000 | 8 / 71 |

The four tested changes were confirmed after 2.76–3.40 seconds of additional recorded audio. The estimated boundaries fell within 110 ms of the joins. These fixtures were used during development and share the same underlying recordings. The results measure this demonstration only.

## Rerun the 16-case FLEURS timing pilot

On the prepared laptop, the manifest, audio, baseline predictions and scorer are in `.local-demo/fleurs-test-pilot`. The commands below replay the same recordings with SraVaani 1.0 on CPU. Only the starting language and WAV path are passed to the detector. The scorer reads the reference joins and transcripts after inference.

```powershell
$pilot = '.local-demo/fleurs-test-pilot'
$cases = Get-Content -Raw -Encoding utf8 "$pilot/references.json" | ConvertFrom-Json
$inputs = foreach ($case in $cases) { '--input'; $case.initial; $case.file }
.\.venv\Scripts\python.exe demo.py @inputs --json "$pilot/predictions-current.json"
.\.venv\Scripts\python.exe "$pilot/score.py" --predictions "$pilot/predictions-current.json" --output "$pilot/scorecard-current.json"
.\.venv\Scripts\python.exe "$pilot/score.py" --predictions "$pilot/predictions.json" --output "$pilot/scorecard-baseline-audit.json"
```

A switch counts as a timing match when the direction is correct and the estimated boundary is within ±0.500 seconds of the file join. The scorer counts every predicted change, including changes to `und`. For the opening-word check it compares the start of the incoming transcript with the incoming reference using the same normalization as word error rate. Each scorecard includes the expected and recognized opening words for all eight switches.

As a separate audio check, the scorer runs voice activity detection on each source recording in isolation. It checks whether the cut falls between the last detected speech in the outgoing clip and the first detected speech in the incoming clip. These speech times are estimates. The exact join times come from the sample lengths of the source files.

### Earlier pause-based timing results

| Measure | Original | Revised |
| --- | ---: | ---: |
| Correct-direction switches within ±0.500 s | 2/8 | 8/8 |
| Median absolute timestamp error across all eight | 0.740 s | 0.204 s |
| Largest absolute timestamp error | 4.710 s | 0.420 s |
| Median confirmation delay from the reference join | 2.840 s | 2.840 s |
| False switches in eight single-language controls (82.92 s) | 0 | 0 |
| Cuts between the source clips' detected speech regions | 5/8 | 8/8 |
| Exact first incoming word / first two / first three | 7/8 · 6/8 · 6/8 | 8/8 · 7/8 · 6/8 |
| Word error rate on mixed recordings | 33/314 (10.5%) | 27/314 (8.6%) |

All four Hindi-to-Bengali and all four Bengali-to-Hindi joins met the half-second target in the revised run. On `hi-bn-3.wav`, the estimate moved from 9.810 s to 5.364 s for a join at 5.100 s. The incoming transcript now starts with the reference words “পুলিশ সুপার”. Confirmation still occurred at 11.000 s. Both runs had three Hindi and thirteen Bengali word errors on the monolingual controls.

This pilot reused eight source recordings and their joined versions during development. The joins include pauses. On the separate original Hindi → Bengali → Hindi demo, the pause-based timestamps were 12.164 s and 18.908 s. Its transcript had nine word errors across 71 reference words, compared with eight in the original run.

## Short Hindi quote and Bengali opening words

Run the two captioned dialogue excerpts, the same 16 FLEURS cases and the eight Common Voice controls offline from the prepared project folder.

```powershell
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\run_switch_checks.py
```

In the film, a three-second window produced a strong Hindi vote at 8 s. The next window contained both languages, so the original two-vote rule discarded the quote. In the voice message the detector confirmed Bengali, but the old energy-based cut at 4.655 s skipped the captioned opening word at 3.009 s. The shorter-window checks and contextual decoding use only the starting language and audio at inference.

| Recording and change | Caption onset | Estimated boundary | Confirmed at | Incoming transcript starts with |
| --- | ---: | ---: | ---: | --- |
| Film, Bengali → Hindi | 6.241 s | 6.080 s | 9.000 s | हाथ मुझे दे दो |
| Film, Hindi → Bengali | 8.361 s | 8.000 s | 11.000 s | বইনি |
| Voice message, Hindi → Bengali | 3.009 s | 2.750 s | 6.000 s | আমি |

All three boundaries fall within half a second of the automatic captions. Both Bengali opening words match. The Hindi quote still omits the ambiguous initial caption word “এই”. The voice message ends with an unconfirmed-change warning. These two drama excerpts guided development and use provisional caption timings. Speaker identity has not been independently verified.

| Regression check | Before the short-quote change | With the short-quote change |
| --- | ---: | ---: |
| Captioned dialogue switches within ±0.5 s | 0/3 | 3/3 |
| FLEURS joined switches within ±0.5 s | 8/8 | 8/8 |
| Correct first incoming words on FLEURS joins | 8/8 | 8/8 |
| Word edits on the joined FLEURS transcripts | 27/314 | 27/314 |
| Confirmed false switches on eight FLEURS controls (82.92 s) | 0 | 0 |
| Confirmed false switches on eight Common Voice controls (43.38 s) | 0 | 0 |

The offline replay saves every timestamp and transcript in `.local-demo/short-switch-all-predictions.json`. The per-recording scorecards are `open-hi-bn/enhanced-scorecard.json`, `fleurs-test-pilot/scorecard-short-switch.json` and `same-speaker-audit/short-switch-scorecard.json` under `.local-demo`.

The idea of localized language evidence is related to work by Liu et al., who trained a model to align acoustic frames with token-level language labels. This demo uses shorter inference windows and token timings from the existing SraVaani 1.0 ONNX model. [Open-access paper](https://arxiv.org/html/2403.05887)

## Rerun the same-narrator benchmark

The local file demo can revise a brief switch once it hears the caller return to the preceding language. It uses strong SraVaani votes on both sides and checks at most two nearby phrases. For this additional check, voice activity locates short groups of speech separated by pauses. Several incoming-script pieces, at least two word beginnings, and agreement at the end of the phrase are required. The original rolling detector still handles continuous speech. File replay assigns language labels to transcript spans. It does not decide the bot's reply language.

When a phrase passes the check, the spans meet 100 ms before incoming speech. The decoder retains the audio at the edges and uses a second view with more trailing silence to recheck the first word. An existing return boundary in voiced speech is protected. The JSON field `decode_end_s` marks the end of the shorter acoustic view when used. `confirmed_at_s` for a revised pair includes the later evidence needed to finalize it during replay.

Run the prepared audiobook, dialogue, FLEURS and Common Voice checks offline:

```powershell
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\onset-check\benchmark.py all
.\.venv\Scripts\python.exe -X utf8 .\.local-demo\onset-check\compare.py
```

The first command verifies the frozen audiobook manifest and WAV checksums and writes new predictions alongside the earlier results. The second produces `.local-demo/onset-check/comparison.json`. The separate `oracle.py` in that directory compares full-context, phrase-only and padded recognition using estimated reference boundaries. The scored demo receives only the WAV and initial language.

| On the prepared laptop | Before | After |
| --- | ---: | ---: |
| Audiobook switches within ±0.5 s | 0/10 | 8/10 |
| Within-sentence subset within ±0.5 s | 0/6 | 4/6 |
| Exact first incoming word on the audiobooks | 3/10 | 7/10 |
| FLEURS joins within ±0.5 s | 8/8 | 8/8 |
| Captioned dialogue switches within ±0.5 s | 3/3 | 3/3 |
| False switches in 18 single-language controls, 160.30 s combined | 0 | 0 |

The eight confirmed audiobook changes give 100% precision, 80% recall and 88.9% F1. Their median absolute error was 0.042 s. Final confirmation required a median of 3.91 s and a 95th percentile of 8.56 s of subsequent recorded audio. This file-based test excludes bot response generation. It took 134 s of wall time to process 143 s of audiobook audio on CPU.

The two missed changes were into and out of the single Hindi word **कौआ**. Its isolated 0.42 s oracle crop produced **गवा** under Hindi decoding. Of the four detected Hindi entries, three opened with the expected word. The first refrain produced **तफा** for **तफात**. All four detected Bengali returns began with the expected word. The remaining Bengali opening, **বলছিল**, is present in a continuing Bengali span. Every earlier benchmark transcript and event matched the prior run. These two books share one narrator, use automatically aligned reference times, and guided this revision.

### Why the player asks on a close first turn

This example assumes all 41 assigned words are distinct and informative.

```mermaid
flowchart TD
    A["42 recognized words<br/>21 English · 20 Bengali · 1 unassigned"]
    A --> B["English share = 21 / 42 = 50.00%"]
    A --> C["Required lead = √21 ≈ 4.58 words<br/>Actual lead = 21 − 20 = 1 word"]
    C --> D["Threshold = 100 × (21 + 20 + √21) / (2 × 42)<br/>= 54.26%"]
    B --> E{"Does English clear the threshold?"}
    D --> E
    E -->|"No · 50.00% < 54.26%"| F{"Has the caller chosen a reply language?"}
    F -->|"Yes"| G["Answer in the saved language"]
    F -->|"No · first mixed turn"| H["Ask once and keep the original request"]
    H -->|"Caller says Hindi"| I["Send the original request to the LLM in its original wording<br/>Set the reply language to Hindi for this conversation"]
```

### Test the conversation handoff locally

Open the microphone view and use **Conversation handoff** to test from a completed transcript or from speech. For a close first mixed turn the player asks once, saves the original request and accepts Bengali, Hindi or English as the next turn. **New conversation** clears the browser conversation. The local model has no clinic calendar.

The optional reply service uses an OpenAI-compatible loopback server on port 17866. With llama.cpp and a multilingual instruction-tuned GGUF downloaded, start it before the player:

```powershell
llama-server -m PATH_TO_MODEL.gguf --alias player-local --host 127.0.0.1 --port 17866 -c 4096
```

### Bias live ASR toward a term list

Replace `assets/context-terms.txt` with a UTF-8 text file containing one preferred word or phrase per line, in its intended output spelling. Blank lines and lines beginning with `#` are ignored. Restart the worker or live player after updating it. To load a file from elsewhere, set `SRAVAANI_CONTEXT_TERMS` to its path before startup. The worker reports `ctc_ws_active` at `/health`. The distributed placeholder enables ordinary decoding until it contains a term.

The ONNX worker uses the NVIDIA NeMo 2.5.0 CTC word spotter and context graph in `nemo_ctc_ws/` with the model's own SentencePiece tokenizer and blank ID. It searches frame log probabilities for a listed phrase, compares its score with the overlapping greedy words, and merges accepted hits at word boundaries. Automatic turn decoding applies this to completed spans. Live previews may differ from the committed text. The separate phone-number evidence path uses unrestricted CTC.

The starting per-token context weight is 1.0, the greedy alignment weight is 0.5, and the pruning beam is 7.0. To calibrate these values, compare term recall, false term insertions, and overall word error rate on held-out recordings with the list active and empty. Include speakers saying the competing words. [NVIDIA CTC-WS documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/word_boosting.html#ctc-ws-context-biasing-word-boosting-without-external-lm)

### Live ASR speaker check

Double-click `Open live language player.cmd` and open **Microphone**. Choose **Off · ASR baseline** or **Observe speaker and overlap** before starting. These modes show ASR output without sending turns to the conversation preview. **Original player · conversation preview** uses the existing automatic handoff.

In Observe mode, speak two separate replies of at least a second, with a pause between them, before trying another speaker. Then try a quiet reply, an interruption while you speak, a side comment in your own voice, and a Bengali, Hindi, or English switch. Each completed turn shows the ordinary ASR endpoint time and, when available, a separate speaker-check time and result. Same-speaker results leave the addressee unknown.

The check covers up to three seconds of audio per turn. A single one-thread CPU worker runs the check after the decoder has produced a completed turn. The transcript does not wait for the result. If the worker is busy, the next check is skipped. Similarity and overlap thresholds are provisional and do not suppress or rewrite transcripts. PCM and the voice reference stay in process memory. The reference is discarded on release or after 90 seconds of inactivity. The checker creates no audio files.

The optional model files belong under the ignored `models/speech-selection` directory. Place the [ECAPA ONNX export](https://huggingface.co/astrolabos/ecapa-tdnn/tree/a97d2ae) at `models/speech-selection/ecapa_tdnn.onnx`. Extract [pyannote segmentation 3.0](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2) into the same directory so that `sherpa-onnx-pyannote-segmentation-3-0/model.onnx` is present.

For caller-only audio, install the project requirements and place `enroll.onnx` and `chunk_int8.onnx` from the pinned [VoxLock ONNX revision](https://huggingface.co/arbazsiddiqui/voxlock/tree/2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2) under `models/speech-selection/voxlock`. Select **Caller-only isolation (trial)** in the microphone player. ECAPA checks the opening replies and VoxLock uses the confirmed caller audio to prepare extraction in the background. On a subsequent reply, the extracted waveform feeds VAD and SraVaani. **This session → Caller-only audio** shows when extraction is active. Until the reference is ready, the normal speaker check still runs. The ASR worker also supports a local trial when started with `SRAVAANI_CALLER_ISOLATION=on` and a gateway sends the call ID. The trial missed the speaker-filtering target and remains opt-in. [VoiceFilter-Lite](https://www.isca-archive.org/interspeech_2020/wang20z_interspeech.html) · [VoxLock](https://arxiv.org/abs/2610.40727)

### Streaming ASR events

Open **ASR event output** on the live microphone page to inspect the latest JSON payload for each event. **Download last final turn JSON** stores the matched event pair on demand. The ASR worker also exposes `GET /events?id=<stream UUID>` after the first existing `POST /stream?id=<stream UUID>&seq=0` audio packet. The player uses `GET /api/events?id=<stream UUID>` after starting its microphone session. The SSE connection carries two event types.

- `transcription` carries the SraVaani text, `final`, `turn_id`, `stream_id`, and `schema_version`. Partial text replaces the previous draft for the same turn. Only `final: true` goes to the downstream LLM.
- `asr_metadata` follows the final transcript for the same stream and turn. `language_changed` is a boolean for a confirmed change from the last established turn language. `language` is the stable Bengali (`bn`), Hindi (`hi`), or English (`en`) route, and `language_mix_pct` describes the recognized words.
- With language detection on, `asr_metadata.senior_voice` shows the local acoustic check. It can start as `pending` and arrive again for the same turn as `metadata_revision: 2`. Upsert by stream ID and turn ID if consuming the events directly. The worker is scheduled after queuing the transcript and initial metadata. The latest turn's JSON download updates when its result arrives. `score` is the acoustic senior heuristic. `senior_hint` becomes true after agreeing clips and is otherwise null.
- `asr_metadata.detected_age` can contain `min_years`, `max_years`, `source: "voice_estimate"` and `model: "vanpy_ecapa_ann_timit"` in revised metadata. It stays null while pending, with less than 1.5 seconds of selected speech, on heavily clipped input or when the model is unavailable. The runtime uses `models/speech-selection/vanpy_age_ann.npz`. The broad display band uses a nominal 15-year margin rounded outward to five-year boundaries and is marked uncalibrated. See `../outputs/age-1218/Report.md` for the comparison and model conversion. It has no calibrated coverage on local callers.
- The age regressor uses the existing local ECAPA encoder and the [published VANPY weights](https://huggingface.co/griko/age_reg_svr_ecapa_voxceleb2/tree/1d2356ac55f51fbd3f327f1b9260860decb21233). To prepare the local numeric weights on another machine, save `model.joblib`, `scaler.joblib` and `config.json` from that pinned revision into a folder and run `python prepare_age_model.py <folder>` with joblib and scikit-learn available for the one-time conversion. The player reads the generated `models/speech-selection/vanpy_age_svr.npz` with NumPy.
- With language detection on, the same metadata revision also adds `audio_quality.input_quality`, `transcript_quality` and any unique doctor-directory suggestions. The acoustic score is a heuristic over a sample of up to six seconds. In **Observe speaker and overlap** mode, a completed overlap result for that turn is included when available. The transcript checks use existing raw and final CTC text and the expected answer field, without running another decoder. `recognition_accuracy_pct` remains null because live audio has no reference transcript. A doctor cue or the expected `doctor_name` field can trigger a catalogue suggestion. The suggestion goes into `names` and leaves the transcript alone.
- A local gateway can set the current device route on `POST /stream` with `caller_on_speaker=1`, `0` or `unknown`. It stays null when the caller device supplies no route. The first stream packet can also provide `field=caller_name|doctor_name|phone|confirmation` for the transcript checks. For echo testing, after starting the stream, send the most recent aligned playback clip with `POST /playback-reference?id=<stream UUID>&first_sample=<zero-based sample offset in the microphone stream>`. Use up to six seconds of mono PCM16 little-endian at 16 kHz, timed against actual playback. `playback_echo_detected` reports a playback match, independently of `caller_on_speaker`. It stays null without usable reference evidence. The microphone player's browser speech synthesis does not supply reference PCM.
- To test the real loudspeaker status locally, install [Android SDK Platform-Tools](https://developer.android.com/tools/releases/platform-tools) and put `adb` on PATH, or install Platform-Tools into the default Windows Android SDK folder. Connect the caller's Android phone by USB, enable and authorize USB debugging, and start an active call on that phone. Start the player's microphone and toggle the phone's speaker during the same recording. **This session** displays the current status. **Technical details → Live loudspeaker status** shows the same status in JSON, even between replies. The player uses Android's reported active call output. Unsupported routes, idle or disconnected devices, and multiple USB Android devices are **Unknown**. The player polls in a background thread and never waits for the phone to transcribe speech.
- The live route update uses `asr_metadata` with `scope: "caller_route"` and a null `turn_id`. Turn metadata carries the route known when the turn ended. `caller_loudspeaker` reports `On`, `Off`, or `Unknown`. The existing `caller_on_speaker` field keeps its boolean-or-null format. Only a caller device or gateway that reports its route can supply it for a remote phone.
- Keep optional checks off the recognition path. The worker is bounded and sheds diagnostics when busy. Additions must preserve the emitted transcript and be checked against packet and final-turn latency on the same audio.

The LLM client can join the two finalized payloads by `(stream_id, turn_id)` and send one structured JSON input. SSE `id` values increase within the stream. Reconnect using `Last-Event-ID` while the stream is retained, and deduplicate replayed IDs. The worker keeps the last 128 events in memory per stream, with a 90-second idle expiry. These events require no JSON file on disk. Existing audio and batch endpoints remain available.

`name_detected` indicates a name candidate in `names`. A NeMo CTC-WS term that is an exact, unambiguous doctor-directory name or alias produces a doctor candidate. Other accepted NeMo terms appear in `context_terms`. The term list must be populated and loaded for CTC-WS hits. Clear self-introductions in Bengali, Hindi, or English can produce a caller candidate. The worker also accepts `field=caller_name` on the first audio packet of a name-collection stream. A name candidate should still be verified by the consumer before using it as a personal or booking detail.

`asr_speed` reports processing time and input duration accumulated since the preceding final turn, plus voiced duration and the processing-to-input real-time factor. Shared processing and input times are `null` if one packet completes multiple turns. `audio_quality.unreliable_speech_pct` is the share of measured VAD speech blocks flagged for clipping or digital dropout. It excludes pauses and uses no extra inference. Clean background speech and missing words may escape this signal. `recognition_accuracy_pct` stays `null` until calibrated against human transcripts.

**Raw SraVaani CTC** appears alongside the live and completed transcript. The `transcription.raw_ctc` object in SSE and the downloaded JSON contains the greedy decoded `text`, `token_ids`, and SentencePiece `pieces` from the same CTC frame scores, with blanks removed and adjacent repeats collapsed. This reading bypasses language token masks, NeMo term replacements, and spelling cleanup. It represents the ASR text tokens. Roman Bangla remains a separate reading based on the finished text.

**English phonetic** gives an English-letter reading of Bengali words in both draft and finalized transcripts. The decoded Bengali stays in `transcription.text`, and the pronunciation appears in `transcription.roman_bangla`. Existing English words are carried through in mixed speech. English-only turns leave `roman_bangla` at `null`. The reading uses the existing offline Roman Bangla pronunciation code and requires no additional ASR pass.

### Language switch detection and silence timing

Set **Language switch detection** before starting the microphone. It defaults to on. With it off, the player runs multilingual SraVaani ASR without acoustic language scoring, script voting, or language switches. Phonetic output, raw CTC, and silence timing stay available. The player also skips its optional speaker and conversation previews in this mode. For the companion worker, send `detect_language=0` on the first `POST /stream` packet. The event metadata reports `language_detection_enabled: false`, `language: null` and `language_changed: false`.

**Silence longer than 1 ms** shows start, end and duration measured on the capture clock, including gaps across packets and at the start or end of a recording. Samples with an absolute PCM16 level of 58 or less count as near-silent, about −55 dBFS. At 16 kHz a qualifying interval needs at least 17 of these samples in a row. A pause with audible background noise may contain no such interval. This signal is separate from the VAD and the normal one-second turn endpoint. The live panel displays the latest 100 intervals. The final turn JSON includes the intervals that fall inside that turn under `asr_metadata.silence`.
