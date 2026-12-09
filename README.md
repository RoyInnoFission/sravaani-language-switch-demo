# Hindi and Bengali call-language switching

A local, CPU-only demo of a caller starting in Hindi or Bengali and switching languages during a recording. The default uses the official SraVaani 1.0 ONNX encoder, CTC head and SentencePiece tokenizer for both language evidence and transcription. The output includes a language and a time range for each transcribed segment. No hospital services or accounts are required to run the prepared demo.

## Run it on the prepared laptop

Open this folder in Cursor and use its PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe demo.py --input hi .local-demo/hi-bn-hi.wav --json .local-demo/switch-demo.json
```

The first input argument is the caller's chosen starting language. Supply `hi` for Hindi or `bn` for Bengali. You can use your own 16 kHz mono WAV. The JSON file is UTF-8 and preserves both native scripts.

To run the five reference cases and evaluate the results, run these commands from the project root.

```powershell
.\.venv\Scripts\python.exe demo.py --input hi .local-demo/hi.wav --input bn .local-demo/bn.wav --input hi .local-demo/hi-bn.wav --input bn .local-demo/bn-hi.wav --input hi .local-demo/hi-bn-hi.wav --json .local-demo/sravaani-results.json
.\.venv\Scripts\python.exe evaluate.py .local-demo/sravaani-results.json
.\.venv\Scripts\python.exe -m unittest -v test_detector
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

The default model directory is `models/sravaani_onnx`. It must contain `encoder-sravaani.onnx`, `ctc-sravaani.onnx` and `tokenizer.model`. Use `--asr-model PATH` for a different location. Model files, audio, the virtual environment and local run outputs are excluded from Git by directory.

## How the switch is decided

1. The router examines incoming audio in one-second steps and keeps up to three seconds of recent context. Voice activity detection ignores quiet windows. It initializes the active language from the caller's menu selection.
2. SraVaani produces unrestricted CTC emissions for each short speech window. The detector counts collapsed letter-bearing pieces in each script. Two consecutive qualifying votes are needed to change language. Scores are proportions of pieces, not calibrated probabilities. A single borrowed or shared word can still be ambiguous.
3. The router buffers recent samples until the decision settles. It estimates the boundary within the earlier audio, preferring a sustained low-energy pause near the transition when present. A span can carry an `unconfirmed_change` flag. An unsupported-language span is labelled `und` and has a null transcript.
4. SraVaani transcribes each span again using tokens allowed for its assigned script. This keeps the output readable in Devanagari and Bengali. The mask does not establish that a word was correctly recognized. Long stretches can be emitted as multiple same-language spans. Silence can leave gaps at the start, end or between spans.

`boundary_s` and `confirmed_at_s` are offsets in the input recording. Their difference is how much later audio the detector needed to confirm the decision. They exclude CPU processing and playback time. This CLI replays files and finalizes the transcript after routing. Microphone integration and live-call latency require separate tests.

The existing Whisper language-ID backend is available for comparison using `--lid-model PATH` with a local multilingual faster-whisper checkpoint. SraVaani still produces the transcript. The default requires only the SraVaani weights and the bundled speech activity detector.

## What the fixture test measures

The two source recordings come from the Hindi and Bengali development splits of Google FLEURS (CC BY 4.0). They have different speakers. The sample builder concatenates their original audio at sample precision in three orders. It also saves each reference transcript. The detector only receives PCM and the starting language. The separate evaluator uses the labels, source durations and reference texts after transcription. [Google FLEURS dataset](https://huggingface.co/datasets/google/fleurs)

| Language | Original FLEURS file | Duration |
| --- | --- | --- |
| Hindi | `10003386135529782184.wav` | 12.240 s |
| Bengali | `10040842285215808423.wav` | 6.600 s |

Word error rate counts substitutions, insertions and deletions against whitespace-delimited reference words after NFC normalization, case folding and punctuation removal. Numerals and spelled-out numbers remain distinct. Reusing two clips in several orders tests boundary behavior. Natural switches by the same caller, shared vocabulary, noise and telephone-quality audio need separate evaluation.

## Measured run on 9 December 2026

| Recording | Detected sequence | Known joins (s) | Estimated boundaries (s) | Decision confirmed at (s) | Word errors / reference words |
| --- | --- | --- | --- | --- | --- |
| Hindi control | hi | — | — | — | 5 / 30 |
| Bengali control | bn | — | — | — | 4 / 11 |
| Hindi then Bengali | hi → bn | 12.240 | 12.130 | 15.000 | 6 / 41 |
| Bengali then Hindi | bn → hi | 6.600 | 6.610 | 10.000 | 7 / 41 |
| Hindi, Bengali, Hindi | hi → bn → hi | 12.240, 18.840 | 12.130, 18.820 | 15.000, 22.000 | 8 / 71 |

The four tested changes were confirmed after 2.76–3.40 seconds of additional recorded audio. The estimated boundaries fell within 110 ms of the joins. These fixtures were used during development and share the same underlying recordings. The results measure this demonstration only.
