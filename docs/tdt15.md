# SraVaani 1.5 microphone and worker

Use Python 3.12. Install the speech-selection, SmartTurn, Sortformer and SepFormer files described in the [microphone manifest](../assets/microphone-models.json) and [speaker setup](three-speaker-models.md). The new classic microphone skips the old sravaani_onnx and Whisper Base files. The model installer below provisions only the new recognition and optional enhancement models.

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

## Optional NVIDIA enhancement for noncommercial research

[NVIDIA Real-time RE-USE](https://huggingface.co/nvidia/Real-time_RE-USE) is a research checkpoint. Review the [model card](https://huggingface.co/nvidia/Real-time_RE-USE#licenseterms-of-use) and [noncommercial license](https://github.com/NVlabs/HMAR/blob/main/LICENSE) before installing. Leave it disabled for commercial use unless separately licensed. No NVIDIA weights or upstream Python files are bundled. The research option loads code from a hash-verified revision, including the online convolution wrappers. The CPU adapter is experimental.

PowerShell instructions for the classic microphone follow.

```powershell
python -m pip install -r requirements-reuse.txt
python prepare_tdt15.py --research-reuse
$env:SRAVAANI_REUSE = 'research'
python run_live_test.py --classic-mic --open
```

Remove the environment variable and restart to disable enhancement. This option changes the classic microphone only. It resamples to 8 kHz for CPU inference, uses three blocks, no extra look-ahead, state caching and overlap-add, and returns 16 kHz audio to both the live draft and speaker-checked turn paths. Frequencies above 4 kHz are lost. The telephone server does not enable NVIDIA processing. Monitor backlog on the target CPU.

## Checks

```sh
python -m unittest discover
python -m tdt15.check_numbers
python -m tdt15.check_runtime
```

The first command runs without model downloads. The second checks candidate coverage using controlled scores and requires 1.5 weights. The last exercises the provisioned microphone, worker and optional NVIDIA path using silence. These checks cannot measure speech accuracy. Before rollout evaluate real consenting speakers, code switches, wrong numbers, overlapping voices, rejected turns and latency on the intended hardware. Do not rely on a single reading for a sensitive value.
