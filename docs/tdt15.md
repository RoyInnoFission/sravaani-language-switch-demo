# SraVaani 1.5 microphone and worker

Use Python 3.12. Install the speech-selection, SmartTurn, Sortformer and SepFormer files described in the [microphone manifest](../assets/microphone-models.json) and [speaker setup](three-speaker-models.md). The new classic microphone skips the old sravaani_onnx and Whisper Base files. The model installer below provisions only the SraVaani 1.5 recognition model.

## Install and run

```sh
python -m pip install -r requirements.txt
python prepare_tdt15.py
python prepare_tdt15.py --verify
python run_live_test.py --classic-mic --open
```

The microphone and `python voicebot_worker.py` select 1.5 when its model directory exists. Existing 1.0 installations keep working until provisioned. Set `SRAVAANI_VERSION=1.5` to require the new model and fail if files are absent. Set `SRAVAANI_VERSION=1.0` and restart for rollback with the original assets. Other CTC labs, the language JSON player and studio remain separate legacy tools. The worker's /health response names the running model.

The [original model](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) and [INT8 conversion](https://huggingface.co/SumanthBolle/SraVaani-1.5-sherpa-onnx-int8) are external. The installer verifies the pinned files in [the release manifest](../assets/tdt15.json), including the MIT license. No weights or microphone data are stored in Git.

## Conversation and numbers

Choose Bengali, Hindi, English or automatic trilingual transcription before starting the mic. Conversation uses TDT prediction and duration decoding with script filtering. The classic microphone keeps Silero VAD, SmartTurn, caller filtering and language voting. CTC emissions, CTC term spotting and the old language-specific final passes are unavailable on this path.

For one number from 1 through 100 select a specific language and **One number**. Speak one number per pause, under three seconds. The decoder ranks language-specific candidates and checks competing readings and alignment. Zero is an out-of-range control. An unconfirmed number may yield no text. The number mode suppresses unchecked drafts. Speak a sentence or telephone digit sequence in conversation mode instead.

The standalone worker accepts mono little-endian PCM16 at 16 kHz on `POST /transcribe?language=bn&field=number` (also hi and en). Check status and value before using a number. The normal phone field is separate. Adaptive or enrolled caller configurations continue to require /stream. The microphone number selector does not change the telephone stream protocol.

The classic microphone sends local 16 kHz audio to the draft and speaker-checked paths.

## Checks

```sh
python -m unittest discover
python -m tdt15.check_numbers
python -m tdt15.check_runtime
```

The first command runs without model downloads. The second checks candidate coverage using controlled scores and requires 1.5 weights. The last exercises the provisioned microphone and worker using silence. These checks cannot measure speech accuracy. Before rollout evaluate real consenting speakers, code switches, wrong numbers, overlapping voices, rejected turns and latency on the intended hardware. Do not rely on a single reading for a sensitive value.
