# Pausing to think in SraVaani

When you stop in the middle of a thought, the live caption can stay open. The website waits for the rest of the sentence before it sends a completed turn to Conversation preview. A clear ending can close sooner. Once a turn has been sent, later words start a new turn.

## General-question microphone timing

The microphone used to replace a long thinking pause with a shorter question-specific deadline. It could close “let me think” after 1.5 seconds even when the speech policy had allowed 3.3 seconds. It now keeps the longer allowance for unfinished speech. The decision uses speech completion, word fragments, hesitation phrases in Bengali, English and Hindi, speaking pace and earlier pauses. If you resume within that time, the next pause is evaluated again. A clear ending can still finish quickly.

During a longer pause the microphone can show “Still listening for the rest of your reply…” even before the first caption appears. No reply is sent on that indicator. Stopping the microphone still finishes the turn immediately. The automatic wait is bounded at four seconds and a verified speaker change can end the turn sooner.

### Preparing final words while listening

The microphone can use part of an existing pause for a final accuracy check. It waits for the same real audio the check would receive at the end of the turn. This includes 250 ms after speech for the English Whisper pass, 500 ms for Hindi precision, and 800 ms for the new long-pause Bengali path. The separate English script check also requires its complete audio window. During longer waits, the new work normally starts within the last 500 ms. The existing shorter Bengali draft path is unchanged.

With voice filtering enabled, the new checks require a corroborated caller and skip playback. One shared background slot limits CPU contention. The draft remains private until the normal speaker and endpoint checks pass. A resumption or revised boundary invalidates the work. If the slot is busy, the existing final pass still runs.

In a paired replay against `7696f18`, 12 recordings (six English, four Hindi, two Bengali) used the same warm models, real-time 160 ms packets shortened near endpoints, and the general-question policy. Each pair alternated which version ran first. A simulated confirmed caller isolated decoding from speaker verification. Timing starts at the detected end of speech and ends when the final packet returns, including the intentional pause. Browser rendering and network time are excluded.

| Time to final transcript | Before | After |
| --- | ---: | ---: |
| Median | 1,056 ms | 925 ms |
| Mean | 1,457 ms | 1,384 ms |

Three clips took longer. First-caption timing changed little. All 12 had identical sampled preview text and language badges, final text, language decisions and turn boundaries. These checks measure consistency on this sample. They cannot establish general recognition accuracy.

### First-turn hesitations and speaking pace

A spoken “uh” can last less than half a second and be transcribed as a regular word. The microphone now checks completion on firm speech as short as 160 ms when a draft exists. It reuses the score for the same pause. On short sounds and restarts, a small local check also looks for sustained voicing and a stable distribution of energy across frequencies. This can protect a hum even when there is no draft. It cannot create speech or authorize a speaker. Expected, explicit yes/no replies still use the confirmation deadline.

The first pause uses the sound, wording and timing available so far. Words per minute require at least three words and 900 ms of speech. Once available, the estimated pace determines how long a short restart usually lasts. A resumption within the same answer contributes immediately. An accepted answer can also teach the next turn how much time the speaker uses to think. That influence fades over subsequent answers. No speaker history is saved to disk by this timing policy.

### Recorded hesitation replay against `420f854`

Run `python benchmarks/hesitation_eval.py` with the local NOTSOFAR meeting files in `.local-demo/gold-eval-2026-12-18/notsofar` and the Smart Turn model installed. The script uses the general-question microphone policy, direct audio in 160 ms packets and no optional final rescoring. It prints counts and does not upload audio. This is a development check of turn boundaries. It does not measure word accuracy or wall-clock latency.

| Same speaker continuing after an inserted pause | Before | After |
| --- | ---: | ---: |
| Thinking sound at the start of a turn | 0/21 | 18/21 |
| Phrase ending in a thinking sound | 4/20 | 20/20 |

The test uses real English speech from seven meetings with 2.2, 2.6 or 3 seconds of inserted silence before the same speaker continues. Some clips share audio. A success requires one turn ending after the resumption. Three isolated sounds still split early. With original audio and natural gaps between adjacent same-channel segments after “uh” or “um”, both versions kept 15 of 16 together.

On a separate check of 56 short replies, four waited over three seconds, compared with zero before. One reply had no scored endpoint in either run. The median wait among scored replies stayed at 1.54 seconds. The extra completion check on short speech takes CPU time. The median local model call in the first timing run took about 62 ms on this laptop. The result is cached across packets for the same pause.

On the existing 99-case multilingual panel, the median silence for complete replies remained 450 ms. The number of incomplete replies still open at two seconds rose from 29 to 32 of 36. All nine pause-and-resume tests stayed together, and 17 of 18 pairs stayed separate.

### Replay comparison with commit `ee2908b`

| Audio-clock check | Before | After |
| --- | ---: | ---: |
| Paused and resumed as a single turn | 5/9 | 9/9 |
| Unfinished speech still open after 1.5 seconds | 0/36 | 33/36 |
| Unfinished speech still open after 2 seconds | 0/36 | 29/36 |
| Finished speech closed within 1.2 seconds | 35/36 | 34/36 |
| Median silence before closing a finished reply | 450 ms | 450 ms |
| Separate completed replies kept separate | 18/18 | 17/18 |

This local comparison used the 99 cases from `benchmarks/turn_eval.py` with 160 ms packets, `endpoint_context="faq"`, transcript matching enabled and Smart Turn installed. It used direct input, cached acoustic outputs and no optional final rescoring. The nine continuation examples include one natural pause and eight inserted gaps. English clips were human speech and the labeled Bengali and Hindi clips were synthetic. One pair of Bengali replies merged. The measurements cover silence on the audio clock and exclude processing time and playback. They are development checks, and a complete-sounding phrase can still trigger an early boundary.

Run `python -m unittest test_conversation_timing` to exercise repeated silent pauses, explicit thinking phrases, speaker filtering, fast confirmations and manual stop.

## Earlier results on this laptop

The same 99 replays ran before the change, in an intermediate trial and with the revised pause rules. The improvements are largest on unfinished speech. Three unfinished Bengali examples closed too early and one complete Bengali example took 1.92 seconds to close.

| Test | Original | Intermediate | Revised |
| --- | ---: | ---: | ---: |
| Unfinished, open beyond 1.5 seconds | 2/36 | 31/36 | 33/36 |
| Unfinished, open beyond 2 seconds | 0/36 | 26/36 | 25/36 |
| Finished, closed within 1.2 seconds | 36/36 | 32/36 | 35/36 |
| Separate replies kept separate | 18/18 | 16/18 | 18/18 |
| Median wait after a completed reply | 1,000 ms | 720 ms | 720 ms |

The eight inserted English pauses improved from 5/8 to 8/8 kept together. The single natural gap stayed together in both versions. The inserted pauses were added to four recorded sentences. A single turn can still contain recognition errors.

| Revised results | Open after 1.5 s | Open after 2 s | Finished by 1.2 s | Separate pairs |
| --- | ---: | ---: | ---: | ---: |
| English, human | 12/12 | 10/12 | 12/12 | 6/6 |
| Hindi, synthetic | 12/12 | 10/12 | 12/12 | 6/6 |
| Bengali, synthetic | 9/12 | 5/12 | 11/12 | 6/6 |

These samples are too small to establish 98% reliability. The three-second examples use controlled speech regions and supplied draft words in automated tests. The labeled audio clips separately check how well the spoken cues survive recognition. A slow speaking rate can increase the wait on an ambiguous pause. This study does not isolate the contribution of pace from the other changes.

### Time to final text

The endpoint timer measures silence on the audio clock. Users also wait for the computer to finish recognition. This laptop fell behind real time on battery. In the first, separate baseline run the six paced clips had a median of 1.71 s to final text. Processing slowed considerably during the session. Only compare timings within the same paired run.

| Alternating paired run, six clips | Original median | Updated median |
| --- | ---: | ---: |
| Adaptive endpoint before caption optimization | 8.83 s | 9.77 s |
| Adaptive endpoint with fewer draft refreshes under load | 8.78 s | 6.60 s |

The final paired run improved the median by about 25%. Five clips got faster. One English example took 8.68 s instead of 7.83 s. Final words matched the original on all six clips. The result still falls short of conversational speed. The harness always supplies 160 ms packets, even under backlog. The actual browser can combine queued packets. These measurements exclude rendering, the phone gateway and bot response generation. [See the underlying measurements](adaptive-pause-results.json).

The running microphone website also passed a local HTTP and event-stream replay. A recorded English example with an inserted 1.3-second pause arrived in 60 packets. The site kept the turn open and returned one final transcript event with a pace estimate. This test bypassed the physical microphone. The automated suite passed 190 tests.

## What the caller sees

Start a new recording in Direct microphone mode. Say “Let me think”, wait about two seconds and continue with “Friday morning works for me”. The page should show “Still listening” during the pause and one completed reply afterwards. Try “একটু ভাবি … কাল সকালে আসব” and “एक मिनट … कल सुबह आऊँगा” as well. Then finish a short sentence, wait for its turn number to appear and start a new request.

**Speaking pace** estimates words per minute during detected speech. Quiet gaps are measured separately. Short replies and implausible word counts do not replace the estimate. Recognition mistakes can affect the estimate. It describes the microphone stream in Direct mode, where any audible voice can influence it. With the caller filter on, only accepted voice matches outside playback update the shared caller history. Restarting the microphone clears the history. Phone streams using the same guarded caller identity share it.

## How the wait is chosen

- [Pipecat Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) listens to up to the last eight seconds of the current turn. The local CPU model is [pinned by revision](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93), under BSD-2-Clause. Run `python -m playback.smart_turn` once in the project environment. The installer verifies SHA-256. The server never downloads a model on a live request. Use `SRAVAANI_SMART_TURN=off` before starting to use only wording and timing.
- A draft is prepared during silence. An unfinished phrase, a filler, a repeated start or a request to wait can override a confident audio prediction. The model score is a cue, not a calibrated accuracy estimate. Pauses remain reversible until an endpoint is committed.
- At least three words and 900 ms of detected speech are needed for a new speed estimate. The history keeps 70% of the prior rate and 30% of the latest usable rate. During a pause the current draft gets 60% weight when history is available. Earlier gaps that were followed by speech also count. A slower delivery can add up to 400 ms to a probable hesitation. Frequent long pauses can add up to 440 ms. The combined wait is capped at four seconds.
- A likely complete reply can finish after 720 ms. Explicit short confirmations can still finish after 550 ms when the gateway asks for one. Structured fields keep their special handling. A clear request to wait gets 3.3–4 seconds. Stopping the microphone explicitly flushes the current turn. A confirmed speaker change can still take priority.
- The browser shows a draft and an estimate. A finished reply includes `speech_wpm` when measurable. The details event records `end_of_turn.pause_policy` for a timed close. Its planned wait starts from detected speech end. The model and the UI can still take more time. Guarded streams withhold the live pace estimate until acceptance.
- For a likely complete, unguarded English or Hindi reply, the existing final decoder can start during silence once its usual audio context is present. A single background job is allowed. New speech invalidates the result. An already-running job can finish, but the old text cannot be sent for the new draft. No action or LLM request is started early.

This combines techniques described in [LiveKit's dynamic endpointing documentation](https://docs.livekit.io/agents/logic/turns/turn-detector/), [Raux and Eskenazi on dialogue timing](https://www.cs.cmu.edu/~antoine/papers/raux_sigdial08.pdf) and [Chang et al. on pauses and disfluency](https://www.isca-archive.org/interspeech_2022/chang22_interspeech.pdf). The timing rules and thresholds are local engineering choices.

## How to read the test

The old implementation was at `7f99993d95cacf0ee0d113c0f37747c872a251b8`. The new implementation runs locally with Smart Turn enabled. Each comparison uses the same audio in 160 ms packets, a new automatic TurnStream with browser preview and the same final speech decoders. The recognizer never receives the labels. One intermediate trial informed the final rules, so this is a development comparison.

- [Pipecat Smart Turn test data](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.1-test) is published under CC BY 4.0. In source order from the first shard, take the first 12 finished and 12 unfinished recordings per language lasting 1–7 seconds, restricting English to non-synthetic audio. The selected Bengali and Hindi examples are synthetic. These labels describe the end of a clip. They do not identify the exact time someone decided to speak again.
- For each clip append four seconds of silence. Estimate the last voice time once with the same offline speech detector in both runs. Measure whether exactly one timed output stays open beyond 1.5 or 2 seconds for unfinished clips, and whether it closes by 1.2 or 1.85 seconds for finished ones. Allow up to 200 ms of early timing difference in the finished test. Missing outputs and extra turns fail. This is a timing proxy. No transcript correctness is implied.
- Join successive pairs of labeled complete clips within a language, with 1.3 seconds of added silence. Require exactly two timed turns with the first boundary before the second file starts. The pairs reuse the individual clips.
- Separately replay the [earlier NOTSOFAR cases](GOLD-EVAL-2026-12-18.md) with actual speech after the pause. Require one timed turn that ends after speech resumes. Four English meeting excerpts have 0.7 and 1.3 seconds of added silence. One excerpt has a naturally occurring annotated gap.
- For the first two complete clips per language, stream at real time and measure when the final transcript returns from the local ASR, relative to the same estimated speech end. Other clips run unpaced. Browser rendering, physical microphone capture, speaker checks, LLM and synthesized replies are outside this measurement. No percentage here establishes reliability on live telephone calls.

## Reproduction

Use the [gold evaluation setup](../benchmarks/gold_eval/README.md) for the NOTSOFAR cases and standard model assets. Put [the first Pipecat shard](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.1-test/resolve/22b4ec796d222da74beac14245603fba7653ac3f/data/train-00000-of-00009.parquet) at `.local-demo/turn-eval/test.parquet`. Preparation uses pyarrow and checks the file hash. The evaluation uses the local audio only.

```powershell
python benchmarks/turn_eval.py prepare
python -m playback.smart_turn
python benchmarks/turn_eval.py after
python benchmarks/turn_eval.py score after
python benchmarks/turn_eval.py catchup --paced-only
python benchmarks/turn_eval.py timing catchup
python -m unittest discover
```

Use a new output tag for each run. For the comparison, run the same harness against the baseline code with tag `before`, then score with `python benchmarks/turn_eval.py score before after`. Keep the runtime and assets identical apart from the pause update. Do not overwrite old predictions.

For paired timing, put an unmodified LF copy of `playback/turn_routing.py` from the baseline commit at `.local-demo/turn-eval/baseline_turn_routing.py` before launching the updated run. The harness checks its hash. It runs both stream implementations on the same loaded model, alternating which version goes first across the six paced examples. The original implementation uses its ordinary final pass. The updated one can prepare a final reading in the background. The separate original run is still used for all boundary metrics.

The full boundary comparison preceded a further caption optimization. The follow-up timing run uses the same six clips with that optimization enabled. When accumulated processing time exceeds the incoming audio budget by 320 ms, optional draft redraws slow from every 480 ms of speech to every 1.44 seconds. The first caption and pause drafts are still prepared normally. No audio is dropped. Caption redraws are independent of turn acceptance and final text.

## Language handoff

The microphone's `asr_metadata` event includes `previous_language`, `language`, `language_changed`, `total_words`, `word_counts` and `language_mix_pct`. The change flag compares established languages across accepted turns in that stream. The website timeline uses language spans to mark changes within one sentence.

In Conversation preview, a completed, accepted turn goes to `/api/dialogue` as `{text, route}`. The server recalculates word votes, respects audio vetoes, and applies the reply preference. It includes `current_turn_asr` in the system message and returns the same object in the dialogue response. Direct microphone mode displays the transcript without sending it to the chat model.

The automatic phone worker supplies `turn_route.words`, `counts` and `percent`. The phone agent includes these in the current model context. The following excerpt shows the first of [two example turns](json-examples/turn-language-mix.json).

```json
{
  "current_turn_asr": {
    "total_words": 20,
    "word_counts": {"bn": 2, "hi": 17, "en": 1, "unknown": 0},
    "word_percent": {"bn": 10, "hi": 85, "en": 5, "unknown": 0},
    "score_pct": 85,
    "previous_language": null,
    "detected_language": "hi",
    "language_changed": false,
    "reply_language": "hi",
    "reply_language_changed": false
  }
}
```

The percentages estimate the share of recognized words using script and spelling. The denominator includes repeated words, acknowledgements and `unknown` tokens such as numerals. `score_pct` is the largest supported language share. Recognition accuracy is a separate measure.

`leader` reports the largest supported share even when the detector holds a switch. `detected_language` tracks the last decisive request and can be null before one is established. `language_changed` becomes true when a subsequent decisive request changes that language. `reply_language_changed` compares the reply languages of successive requests. A standalone “Switch to English” is confirmed locally. The next request shows `preferred_reply_language` and `reply_language` as `en` even if the caller continues in Hindi. When the bot asks for clarification, the original request keeps its own counts.
