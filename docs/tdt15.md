# SraVaani 1.5 microphone and worker

Use Python 3.12. Install the speech-selection, SmartTurn, Sortformer and SepFormer files described in the [microphone manifest](../assets/microphone-models.json) and [speaker setup](three-speaker-models.md). The new classic microphone skips the old sravaani_onnx and Whisper Base files. The model installer below provisions only the SraVaani 1.5 recognition model.

## Install and run

```powershell
python -m pip install -r requirements.txt
python prepare_tdt15.py
python prepare_tdt15.py --verify
# In PowerShell, select the optional 1.5 model for this session.
$env:SRAVAANI_VERSION = "1.5"
python run_live_test.py --classic-mic --open
```

The classic microphone and telephone worker default to 1.0 even after provisioning 1.5. Set `SRAVAANI_VERSION=1.5` in the launch environment before starting either service. Set `SRAVAANI_VERSION=1.0` and restart for rollback with the original assets. Other CTC labs, the language JSON player and studio remain separate legacy tools. The worker's /health response names the running model.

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

## Name and number vocabulary

Speech mode loads the UTF-8 phrase lists in tdt15/names-and-numbers.txt and tdt15/additional-terms.txt. Restart the worker after changing them. A matching prefix gives likely continuations a small score bonus. Final transcripts also use the spelling and spacing of complete, uniquely matching names from tdt15/roster.csv. Partial names are left alone.

For short number-like speech, a phonetic match can trigger another check against the same encoder frames. A correction requires a strong and unambiguous number score. Ordinary sentences do not undergo a global search and replace. Timed captions keep their original token offsets and may differ from the final result. One number mode keeps its existing multilingual verification.

To rebuild the combined list and numbers-0-100.txt, run python -m tdt15.build_context with the path to the original one-phrase-per-line names file. After preparing the 1.5 model, run python -m unittest tdt15.check_context tdt15.check_numbers to verify the vocabulary and number checks.

## Speaking speed in SraVaani 1.5

Final turns expose the following fields in the worker JSON, ASR metadata and microphone dialogue's current_turn_asr. A single-turn worker response also includes them at the top level. For multiple turns read each entry in turns.

| Field | Meaning |
|---|---|
| word_count | Whitespace-separated words in the final transcript |
| voice_activity_ms | Time classified as active speech within accepted Silero regions, rounded to milliseconds |
| total_duration_ms | Input audio from the preceding turn boundary to this endpoint, or the supplied clip duration for a single utterance |
| silence_ms | Total duration minus detected speech, including non-speech noise and waiting audio |
| speech_wpm | Recognized words times 60 divided by active speech seconds, rounded to whole words per minute |
| average_speech_wpm | Sum of recognized words times 60000 divided by the sum of active milliseconds for accepted turns |

The existing speech_ms field uses the same active duration. The ASR worker keeps a running average per call ID in memory for up to 128 calls, expiring after ten minutes without an accepted turn. Without a call ID the average covers the current stream. A standalone utterance has no prior history. Repeated packet sequences do not add a turn twice.

For example, seven words in 2304 ms of speech give 182 WPM even with 1408 ms of additional silence. The endpoint detector still joins brief pauses for recognition. Inactive VAD frames within those regions do not count toward speed. Rates are null when no words or no active speech are available. Very short answers can give unstable rates. The pause controller retains its separate reliability checks before learning a pace. VAD estimates can include noise mistaken for speech.

## Playback interruption signal

Use the streaming worker with a stable caller ID and mark the packets captured while the assistant is speaking with during_playback=1. Clear it when playback ends. The live microphone uses X-During-Playback. Unguarded or unverified input cannot interrupt playback. Adaptive mode requires an aligned playback reference for echo control, supplied through the existing render channel or playback-reference interface. The strict target-only mode continues to mute playback packets.

The streaming response exposes an integer interruption. A new 1 means the playback controller should yield to the caller immediately. Handle it once for the current reply and deduplicate packet retries. A 0 means continue. Do not cancel merely because VAD, a transcript, or caller_match is present. The legacy verified_interruption boolean is retained on live triggers. A control signal does not authorize an action or publish a partial transcript.

The accepted turn stores interruption for the final worker result, ASR event metadata, final transcription event and current_turn_asr in the microphone dialogue. The final flag is historical. Do not cancel a later reply because an earlier turn interrupted playback. Rejected turns have 0. For a capture with multiple turns, the final worker flag indicates whether any accepted turn interrupted. Inspect turns for individual decisions.

A caller may start a normal request during playback without saying a stop command. The existing caller verification, echo, speech activity and interference checks must pass. Short requests can qualify at 160 ms of active speech, ordinary phrases at 480 ms and single longer answers at 640 ms. These are minimum evidence requirements, not guaranteed response times. The decoder and speaker verification may need more audio. Isolated acknowledgments such as hmm, okay, হুম and अच्छा जी do not qualify. The system cannot reliably distinguish a verified caller addressing someone nearby from a caller addressing the bot.

Run python -m unittest test_interruption_signal test_conversation_timing for the control and timing checks.

## Reply-language switching

In adaptive or target-only microphone dialogue, the first substantive turn
can establish a reply language. After that, two consecutive verified turns
in the same other language are needed for an offer. Each needs at least
600 ms of speech and distinct grammar cues including a strong cue.
Names, numbers and script alone do not trigger offers. A short unclear
answer gets one clarification. A verified yes switches languages and a no
keeps the current one. Both resume the held request.

After a choice, the system tracks cues for 15 seconds without asking.
A new qualifying turn can trigger an offer once the cooldown expires.
Explicit commands such as “Speak Hindi” or “ক্যান ইউ স্পিক ইন ইংলিশ”
take priority even during cooldown. For a garbled mixed-script English
command, the stream can retry up to six seconds of audio once. Only a
complete command is accepted. The original transcript remains available.

For the streaming worker, use automatic detection, caller verification and
a stable call ID. Read each verified turn's `reply_decision`. Use `language`
for the reply and `content` as the request for `answer`, or as the prompt
for `ask`, `waiting` or `confirm`. The turn's outer `language` remains
the ASR language. Stateless transcription does not track a conversation.

Run `python -m unittest test_language_guard` to check the policy.
