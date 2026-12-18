# Bengali thinking pauses and time to final text

Measured locally on 18 December 2026. **The two reliability targets remain unmet.** The clearest improvement is faster typical delivery. The most important remaining failure is an unfinished phrase that sounds like a complete sentence.

## New talk-show recordings kept out of tuning

This is the most useful result for judging generalization. Sixty real Bengali excerpts from two programs supplied 20 pairs and 20 separate finished replies. The long pauses are controlled. Each pair joins adjacent excerpts from the same source with enough silence to make the gap two seconds. A person can finish a thought without finishing a sentence, so these tests are a proxy for conversational intent.

| Continuation test | Before | After |
|---|---:|---:|
| One automatic final after the two-second pause | 6/20 (30.0%) | 14/20 (70.0%) |
| One final with a matching word on each side | 6/20 (30.0%) | 14/20 (70.0%) |
| Word error rate on joined excerpts | 23.85% | 23.43% |

| Version | Under 1 s | Median | 95th percentile | Slowest | Word error rate |
|---|---:|---:|---:|---:|---:|
| Before | 2/20 (10.0%) | 1137 ms | 1941 ms | 2176 ms | 21.05% |
| After | 17/20 (85.0%) | 755 ms | 2620 ms | 2767 ms | 21.05% |

All six failures in the new version were early splits. Several drafts ended in nouns such as “বর্তমান সরকার” and sounded finished to the audio model. Three finished replies went the other way. The system waited for more speech after a complete sentence, including “অনেকগুলো মুভি থিয়েটার আছে”. That made the slowest deliveries worse even as 17 of 20 came back in under one second.

## Earlier interview and lecture tests

These examples influenced development. Use them to see where the changes helped and where they cost time. The 80-clip follow-up used 30 adjacent pairs and 20 finished replies.

| Continuation test | Before | After |
|---|---:|---:|
| One automatic final after the two-second pause | 7/30 (23.3%) | 27/30 (90.0%) |
| One final with a matching word on each side | 5/30 (16.7%) | 25/30 (83.3%) |
| Word error rate on joined excerpts | 31.09% | 29.27% |

| Version | Under 1 s | Median | 95th percentile | Slowest | Word error rate |
|---|---:|---:|---:|---:|---:|
| Before | 3/20 (15.0%) | 1038 ms | 1391 ms | 2012 ms | 27.96% |
| After | 15/20 (75.0%) | 792 ms | 1154 ms | 2652 ms | 27.96% |

The original comparison included 107 source clips, with 31 additional clips used for initial development. The two rows involving 14 gaps use the same recordings. Eleven of the 14 natural gaps were at most 608 ms. Only one exceeded one second. Keeping all the natural gaps together would still give weak evidence about a two-second hesitation.

| Original comparison | Before | After |
|---|---:|---:|
| Untouched internal gaps of 320 to 1,056 ms kept together | 13/14 (92.9%) | 14/14 (100.0%) |
| Same gaps lengthened to two seconds kept together | 3/14 (21.4%) | 6/14 (42.9%) |
| Unfinished excerpt left open for more than two seconds | 31/57 (54.4%) | 57/57 (100.0%) |
| Two completed replies separated correctly | 18/18 (100.0%) | 17/18 (94.4%) |

| Version | Under 1 s | Median | 95th percentile | Slowest | Word error rate |
|---|---:|---:|---:|---:|---:|
| Before | 10/36 (27.8%) | 1032 ms | 1340 ms | 2360 ms | 27.45% |
| After | 31/36 (86.1%) | 792 ms | 1491 ms | 2744 ms | 26.80% |

The 57 unfinished excerpts stop before a continuation. They only measure how long SraVaani waits. Extending a natural gap can also put a two-second break between two complete ideas. The separate-reply control checks the opposite failure, where waiting too long merges two requests. The categories should be read individually.

## What changed

- Bengali word order, conditionals, relative clauses, unfinished objects and hesitation phrases now inform how long the system listens. Speaking rate and earlier pauses can stretch a likely thinking pause. For example, “আমি যদি কাল” needs more words.
- A confident ending can close after 640 ms. When the signal rises sharply at the cutoff, the system can wait once for up to 128 ms to check whether the speaker has resumed. An energy rise alone cannot produce a transcript.
- In direct microphone mode, eligible Bengali audio can start a private higher-precision reading while the system is waiting. Longer Bengali segments can start that work alongside the first draft. An accepted final still needs a confirmed boundary and validation against the current draft. Resumption invalidates the prepared result, and caller verification disables speculative recognition.
- The first faster version split two unedited recordings when speech came back 32 ms before the cutoff. Rechecking the rising signal corrected both. The remaining risk is an ending that makes sense both as a full answer and as the start of a longer thought.

## Local website verification

Four selected examples were replayed in real time through the local HTTP microphone endpoint with automatic language selection, live preview and voice diagnostics. Each produced one Bengali final event, end-of-turn metadata and no held replies. These are functional checks on previously used material, with no physical microphone or browser rendering in the timing.

| Source IDs | Result | Time from estimated last speech to HTTP final |
|---|---|---:|
| 151 | Finished question | 730 ms |
| 28 | Finished statement | 659 ms |
| 59 | Finished statement | 735 ms |
| 182 and 361 | One reply across a two-second gap | 3,382 ms |

In the joined example the speaker paused after “প্রচারণার জন্যে” and continued with “তিনটি পরামর্শ দিন আমাদের”. The system waited 2.27 seconds at the first gap, so the next words stayed in the same turn. The last word “আমাদের” triggered another 2.715-second wait, even though the speaker was done. This is a real example of the delay still caused by an ambiguous ending.

To reproduce the behavior with your voice, use Direct microphone and automatic language selection. Say “আমি যদি কাল”, wait two seconds and continue with “সকালে আসি তাহলে কি হবে”. Open **Turn details** to check **Time to text** and the number of finished replies.

## How to interpret the numbers

We screened 1,514 unique clips from [BanSpeech](https://huggingface.co/datasets/nahida39/banspeech) and selected 278 for testing. These are recordings of people in interviews, lectures and talk shows. They do not establish phone-call performance, speaker independence or coverage of every Bengali accent. The sources were new to the local evaluation. Exposure during upstream model training is unknown. BanSpeech provides reference text. Selection of complete and unfinished examples used local judgments. The corpus has no verified thought or turn-boundary labels here.

The baseline used the local adaptive pause system immediately before these Bengali changes. Each build received the same audio. The laptop used an Intel Core 5 120U on AC power. The streaming model was warm, with automatic language selection and browser preview enabled. The direct recognition tests excluded caller verification. Only the 20, 20 and 36 finished-reply trials above used real-time packet pacing. Final delivery was timed from the last speech estimated by a separate offline voice-detection pass until the streaming API returned final text. A percentile from 20 trials is sensitive to just a few examples. CPU load also varied between runs.

These times exclude browser rendering, network transit, answer generation and voice playback. A single final can still contain wrong words. Word error rate was calculated separately using the human references. A matching word on each side is a minimal check that both parts survived.

[Detailed scores and missed case IDs](bengali-pause-results.json) · [Replay procedure and checksums](../benchmarks/BENGALI-PAUSES.md)
