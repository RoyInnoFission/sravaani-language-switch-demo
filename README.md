# Hindi, Bengali and English call-language switching

## Doctor names and pronunciation

The reviewed Sonoscan directory contains 93 distinct English names in
`assets/doctor-names.json`. Its Bengali aliases are inferred matching aids and
can be reviewed in that file. Exact alias matches return the directory name in
`doctor_matches`. This metadata describes a lexical match.

Three reviewed full-name variants can be normalized with a nearby Bengali doctor
cue. For example, `ডাক্তার তিনাকী মুখার্জি` becomes `ডাক্তার পিনাকী মুখার্জি`.
`শঙ্করপসাদ সাহা` and `শঙ্করপসাদ সহা` can become `শঙ্করপ্রসাদ সাহা` in that context.
The original text and explicit `name_corrections` remain in the result. A nearby
negation blocks the correction. Partial names and surname similarities require
review. Additions to the correction list need their own audio and regression checks.

Batch results expose `raw_bangla`, `doctor_matches` and `name_corrections`.
Live spans retain `raw_text` when corrected, final turns include the correction
metadata, and the microphone displays each applied directory correction. The
gateway receives the corrected final transcript. Word counts and turn endpoints
are retained by the reviewed replacements, including names split across spans.

Roman Bangla uses reviewed readings for Priyanka and observed vowel/glide losses,
including `সাড়ে → sare`, `ময়ূর → moyur` and `নিয়ে → niye`. Standalone Bengali
letters use short readings. Assamese-script ৰ and ৱ are handled within Bengali
pronunciation conversion. These reading choices can be reviewed in
`playback/roman_bangla.py`.

The 15-clip before/after CPU replay retained identical raw ASR hypotheses and audio
hashes. Directory normalization changed two transcripts and pronunciation changed
five Roman lines. This validates postprocessing behavior. Clip-specific human name
references are still required to measure name recognition accuracy.

New batches use mode `bengali-only-roman-v2`. Create a new output folder after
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

## Open the microphone player

On a new Windows checkout, first install the Python environment below. Download and extract the official SraVaani ONNX files for microphone inference. Recording replay needs only the Python environment and the files in this repository. [Model download](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0#onnx-export)

Double-click **Open live language player.cmd**, or run this from the repository directory.

```powershell
.\.venv\Scripts\python.exe playback/live_server.py --open
```

Press **Start microphone**, allow access in Edge or Chrome, and speak when the status says **Listening**. Recent words and boundaries can change as more audio arrives. **Stop microphone** releases the input device and finishes the transcript. Microphone audio is processed in memory on the laptop. The service listens on `127.0.0.1:17863`.

Opening the microphone tab starts loading the model. Capture uses 20 ms frames, normally sends 160 ms of audio per request, and shortens the last packet to reach the one-second boundary. The browser requests noise suppression and echo cancellation. The first caption is provisional. Speech detection lets the server finish an utterance during a pause even when steady background sound continues. Another person speaking nearby can still affect captions and language detection.

In an earlier real-time HTTP replay on one Windows CPU, the Bengali recording with a Hindi quote and recorded rain reached its final caption 3.13 s after the clip ended (previously 8.53 s). Both versions made eight word errors. The English recording with rain finished in 1.19 s (previously 7.18 s), with ten word errors compared with eight previously. The five-second rain-only control produced zero temporary language switches compared with two previously. A Hindi recording played over quieter English speech still included words from the background speaker. These were single runs using a warm model, human Kathbath and FLEURS recordings, and speech 10 dB above the background. Replay bypassed browser audio processing and the physical microphone.

The microphone estimates the language mix of each turn from recognized words in Bengali, Devanagari and Latin script. A pause of one second after the last detected speech finalizes the turn. Longer uninterrupted speech stays one turn across internal audio buffers. The multilingual and language-conditioned CTC paths share the encoder. With `N` recognized words and the top two language counts `a` and `b`, the leading language clears the switch threshold when `a - b >= sqrt(a)`. The corresponding percentage threshold is `100 * (a + b + sqrt(a)) / (2*N)`. This is a routing heuristic. The decoder refines the transcript and scores the complete sentence during the pause. It discards this result if speech resumes before one second. A challenger must clear the same threshold to replace the live route. Close results retain the incumbent when it still has word evidence. With no incumbent, the leading language initializes the route. A close result keeps the multilingual wording. Numbers without letters are unassigned. Loanwords may be attributed to the script used by ASR.

To prepare the low-latency CPU encoder once, run the following commands inside the ASR environment. The converter needs temporary disk space for the full-size source weights. It writes a separate, roughly 640 MB INT8 encoder under `models/sravaani_onnx/stream-int8`. Streaming loads it on the next process start. Installations without a matching conversion use the full-precision encoder. The existing classifier and CTC weights are reused.

```sh
python -m pip install onnx
python prepare_stream_encoder.py
```

The companion worker exposes automatic turn routing to the voice gateway. Run `python voicebot_worker.py --port 8104` and configure the gateway's `asr_url` to point to that local worker. Its health response advertises `automatic_turns`. The gateway streams foreground audio to `/stream` and hands the mixed transcript and the selected reply language to the agent once the turn ends.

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
