# Reply language when ASR chooses the wrong script

## Short replies and phonetic text

“Yes”, “naa”, “हाँ जी”, “হ্যাঁ”, “না” and similar responses remain in the transcript and reach the assistant. Saying them repeatedly gives no extra language evidence. An explicit request such as “speak Hindi” can still set the reply preference immediately. An automatic switch must meet all three conditions.

- Two distinct informative words with matching audio. Require three if there is less than 960 ms of speech (two acoustic steps), competing content in another language, or substantial repetition. Silence adds no evidence.
- A lead of at least the square root of the leading distinct count over the runner-up.
- No unresolved audio or phonetic conflict. The accepted language persists across streams with the same call ID. A provisional caption cannot update that preference.

The timeline still shows each span's script. The switch list and the live badge use evidence from the individual span. The complete turn controls the assistant's automatic language. The fields `counts`, `percent`, `leader`, `score_pct` and `threshold_pct` preserve the original script statistics. Use `decisive` for routing. See `switch_candidate`, `switch_words`, `switch_min_words` and `switch_reason` to explain a hold.

If a single script contains at least two characteristic cues from the other Indic language, the decoder checks the native-script reading of the same audio. For instance, “মুঝে পানি চাহিয়ে” can become “मुझे पानी चाहिए” when the Hindi candidate supports it. The check reuses existing CTC scores, checks marker order and consonants in intervening words, and rejects digit or polarity risks. The original model reading stays in `raw_ctc`. An unconfirmed result retains the text and holds the conversation language. The marker list is limited. Shared words, names, incomplete phrases and unexpected spellings can still defeat it.

### Design references

[Amazon Transcribe](https://docs.aws.amazon.com/en_en/transcribe/latest/dg/lang-id-stream.html) requires at least one second of speech for streaming language identification. [Azure Speech](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-identification) distinguishes continuous language changes from foreign words inside a sentence. [Sarvam](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/streaming-api) provides separate modes for code mixing and transliteration. The word counts and timing above are local choices for this ASR.

### Local replay against b1048e9

| Test with an established language | Before | After |
| --- | ---: | ---: |
| Unwanted reply changes on 25 isolated acknowledgements | 0 | 0 |
| Unwanted changes on the same clips repeated three times | 17 | 0 |
| Reply matched the source language across 251 full clips | 246 | 244 |

The short set used timestamped English “yes”, “no”, “yeah” and “ok” from NOTSOFAR meetings. Each repeated case reused the same audio three times. One isolated clip had no accepted speech. The full panel used 112 English, 119 Hindi and 20 Bengali clips. Each started with a different established language, Bengali for English and Hindi, Hindi for Bengali. We replayed 16 kHz audio in one final packet with script matching enabled, FAQ timing, cached encoder outputs and optional precision passes disabled. Two additional short Hindi replies of 480 and 580 ms retained the earlier language. This panel guided the settings and does not estimate production accuracy. Script repair has controlled regression cases. These recordings do not establish a phonetic repair rate.

In a separate replay in 160 ms packets with precision passes enabled, the same 50 short inputs and 5 Hindi openings produced 54 completed turns. None changed the established reply language. Only 10 inputs produced a live preview, and all 10 retained the badge. Seven multilingual replays retained earlier text in all 187 sampled prefix comparisons. A short Hindi fragment still appeared in two Bengali continuations.

For a controlled check, three genuine Hindi recordings were paired with deliberately inserted Bengali-script readings. Cached audio scores restored the corresponding Hindi text twice. The third case held because “হ্যাঁ” could be an affirmative answer while the candidate said “हैं”. These are simulated transcription errors.

## Switching languages without a pause

The microphone previously used the reply language to decode the entire live caption. When that choice changed, it could rewrite an earlier Bengali phrase in Hindi or English. A later language could also erase a short middle phrase from the final sequence.

The caption now reads only the open span using its own language. Completed spans supply the earlier text. The live language indicator follows a supported change in the current span. The assistant still chooses its reply language separately. The word minimum applies to the language decision. Audio boundaries remain independent. The recognizer uses nearby speech windows where both the sound and the unmasked text support the same language. When there is a quiet dip nearby, it can move the split away from a syllable. Words under recognition and the exact switch point can still change as evidence arrives.

In seven local microphone-style replays with 160 ms packets, two Bengali → English → Hindi examples previously lost either the first or middle language in the final text. Both now retained all three, in order. English → Bengali → English and Bengali → Hindi → Bengali also retained their order. One recording contained natural Bengali and English speech. The other six joined trimmed speech clips, so speakers and recording conditions could differ. Two of those six crossed an endpoint, and their later Bengali audio still contained a short incorrect Hindi fragment.

For each detected boundary, we checked whether each subsequent visible preview starting its active span at or beyond that boundary preserved the completed text from the final transcript. All 194 comparisons matched in the uncached replay. The same preview can contribute to more than one boundary check. This measures consistency after a split, not word accuracy or the time needed to detect the split. The test used direct audio input without the speaker filter. Run `python -m unittest test_stream_switches` for the automated cases.

## Recognizing English written in another script

A caller saying “a cheap coffee shop” produced Bengali text. The script vote then counted three Bengali words and authorized a change of reply language. In another recording, English speech produced an empty English candidate and the fallback Hindi text won the vote.

Automatic turns now check whether the detected language and the transcript agree. A conflicting single-script result cannot by itself change an established reply language. The same safeguard applies to repeated laughter. A brief, weak Hindi or Bengali segment surrounded by the other language can be decoded with its neighbours. A sustained switch remains separate.

For disputed short replies, the local multilingual Whisper base model checks the audio without being told the language. Only a confident English result with a usable transcript can replace the draft. The final word counts and language then come from the corrected text. The original greedy CTC output stays in `raw_ctc`. Look for `en_verified` in the turn's `decoders`. This runs after caller acceptance and skips structured fields, context matches, digits and multi-span turns.

Place the local multilingual faster-whisper checkpoint under `models/whisper-base/` to enable verification. The English-only checkpoint cannot verify language. No model downloads occur during calls. With the checkpoint absent or `SRAVAANI_VERIFY_ENGLISH=0`, disputed turns keep the ASR text and cannot by themselves change an established preference. A first turn can still have the wrong language. Clients should use `decisive` when updating an existing preference and avoid switching on partial captions.

## Local replay results

Compared with commit `c589f8b`, the same 251 saved clips were decoded twice per revision, with `SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE` on and off. The table counts clips whose final language label differed from the panel label, including tentative results.

| Source language | Clips | Matching on, before → after | Matching off, before → after |
| --- | ---: | ---: | ---: |
| English | 112 | 7 → 2 | 9 → 3 |
| Hindi | 119 | 0 → 0 | 0 → 0 |
| Bengali | 20 | 1 → 1 | 1 → 1 |

Across individual turns the number of **decisive** wrong-language results fell from 4 to 0 with matching on and from 6 to 0 with matching off. With matching on, the four original errors comprised two English-to-Bengali, one English-to-Hindi and one Bengali-to-Hindi decision. No full Hindi clip was routed to Bengali. Six Hindi clips contained some Bengali script before the change and two still did afterward. A Bengali sentence containing a Hindi fragment was restored to Bengali.

Remaining errors include “Greek restaurant” and “Hello”. With matching off, “Free restaurant” also failed. The Bengali-labeled clip `bn-0051` yielded repeated “हा” and now abstains from changing the reply language. The coffee-shop clip now reads “the cheap coffee shop”, with the correct language and an incorrect article. Some correct but disputed transcripts also become tentative, which can delay a genuine change.

## How this was tested

- The panel used 112 saved English, 119 Hindi and 20 Bengali samples from earlier local evaluations. Replay used 16 kHz mono PCM, one final buffer per clip, FAQ timing, automatic language detection and the worker's `final_result`. Optional Hindi, Bengali and English precision passes were disabled to isolate routing. Identical encoder inputs reused cached outputs. Local multilingual Whisper base was present for the new check.
- A separate microphone-style replay used 160 ms packets with a one-second trailing pause, transcript matching and the usual precision passes. It included 17 problem or control clips and eight paired FLEURS recordings. All four Hindi-to-Bengali and all four Bengali-to-Hindi pairs produced the expected sequence of decisive languages. Some extra fragments remained tentative.
- Six isolated checks on five selected English clips with warm models took 276–423 ms for verification alone. This excludes silence detection, caller checks, network time and speech synthesis. Cold starts and concurrent jobs were slower.
- Run `python -m unittest test_script_conflicts` to check the routing rules without speech model files, or `python -m unittest discover -p "test_*.py"` for the suite. The recordings and model weights stay local.

These recordings guided development. The small Bengali sample and the absence of live telephone traffic limit what these figures predict about actual calls.
