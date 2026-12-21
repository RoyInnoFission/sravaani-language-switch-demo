
## Live captions independent of speaker verification

1. At b32a8d8, TurnStream.feed replaces original audio with gate output before the browser decoder sees it. The 18.93 s report recorded six failures, zero passed samples and no references. Only the final duration failure is known. Reproduced the zero-output mechanism with synthetic short regions. Telephone worker has no browser preview. One regression test passed.

2. python -m benchmarks.direct_caption on NOTSOFAR measured 6 edits and 5 deletions in 21 reference caller words, 0/2 exact first words, 0/1 bystander turns admitted or authorized. Mixed opening has no reference and is counted separately from caller words. Guarded packet p50/95/99 was 2/161/782 ms. The caller clip repeats the clean source of the mixture. MEASURE_DRAFT enables the phase 3 comparison.

3. Added original-sample ASR with time-indexed revisions, a six-second rolling boundary and explicit release at stop. Both direct tests passed, including sample zero and long input.

4. Isolated provisional decoding from the speaker lock and reference updates. Only a guarded focus browser session creates a draft. No draft can seed a reference, enter events or receive a receipt. Three tests passed including a locked verifier and replay.

5. Added sample-aligned exclusions for confident other, competing voice and playback decisions. Unknown overlap stays provisional. Quiet packets seal short replies and Stop flushes partial packets. Five direct tests passed.

6. Set MEASURE_DRAFT=1 and DRAFT_MALDA=1 then run python -m benchmarks.direct_caption. Same 12 Malda clips (stride 400) gave 28/150 word errors, 5 deletions, 0 blanks and 9/12 correct first words in isolated drafts versus 50/150, 25 and 1 blank in guarded streaming. First nonempty draft estimated p50/95/99 536/557/559 ms in offline replay, excluding network and contention. English isolated caller drafts had 8/21 errors, 4 deletions, 0/2 exact first words but both returned text. Raw bystander draft visible in 1/1 trial before exclusions. Guarded results unchanged including zero bystander permission. Mixed clip has no gold. No identity threshold changes from these small samples.

7. Node syntax, node benchmarks/test_direct_client.js and 353 Python tests passed. A separate 480 ms packet chain flushes on Stop, bounds unsent audio at 12 seconds, and removes excluded words after late decisions. No additional model copy. Draft inference shares CPU with caller processing.

8. Run python run_live_test.py --caller-focus --port 18283 and visit http://127.0.0.1:18283/#microphone. Press Start microphone. The unverified draft can include nearby voices, including unresolved overlaps, and stays on the page after Stop. Only speaker-checked turns enter normal results. Diagnostic downloads carry draft timing and counts only. python -m benchmarks.direct_http replayed mixed onset plus caller at wall-clock pace. First draft response arrived at 598 ms, 164480/164480 samples processed, 23 draft words before final flush, 0 ms through guard and zero receipts. HTTP p50/95/99 draft 158/244/249 ms, guard 25/47/121 ms. This measures response time, not screen paint. Updated Node fixture to supply the browser clock after the first timing test failed. Node checks and 353 Python tests passed. Private session audio was unavailable for replay. No production rollout.

## Restored microphone loop on 18284

1. Compared d4415f1 (18279) with 4e6a46d (18283). The latter selects FocusGate and renders cumulative raw drafts instead of LiveCaption. The former selects AdaptiveGate and completes the opening without waiting for verification. Five direct-path tests passed. Neither version was rolled back.

2. A deterministic 160 ms packet reached the older decoder byte for byte. Focus held the same packet for enrollment. One comparison test passed.

3. Kept independent raw audio decoding and the filter report available without enabling blocking focus enrollment. Five direct tests passed.

4. The new --classic-mic launch option selects the original AdaptiveGate with the checked model stack. Other launch options remain available. Opening audio is provisional and may include other people. Six tests passed.

5. Original live preview and endpoint controls own the display. The independent decoder covers the first onset until the normal preview arrives and retires on the first completed reply. Node test confirmed a late result cannot overwrite the normal caption or redisplay a completed reply.

6. With SRAVAANI_CALLER_FOCUS off and SRAVAANI_CLASSIC_MIC on, python -m benchmarks.focus_stream reproduced d4415f1 results. Four of five caller turns, one exact first word, 12 errors and five deletions in 30 words, neither bystander admitted or authorized. Identity remained provisional. Packet p50/95/99 3/201/352 ms. python -m benchmarks.malda_eval --stream --stride 400 reproduced 42/150 errors, 15 deletions, no blanks in 12 clips, RTF 0.582. No calibration changes.

7. Prevented draft flicker when a normal preview briefly disappears. Node client regression test passed for delayed responses and preview withdrawal.

8. Launch python run_live_test.py --classic-mic --port 18284 and open http://127.0.0.1:18284/#microphone. Original live words and newest-first replies, simplified direct start and downloadable report. First speakers may include nearby voices. HTTP replay showed a provisional onset, 43 opening preview packets, one finished opening, no bystander text and two later caller turns without authorization while identity remained ambiguous. Node client test and 355 Python tests passed. The independent 18283 build remains available.

## Continuous transcription on 18285

1. At adf4657 the client sent draft-end on its first completed reply and refused every later draft packet. Reproduced in the Node client test. This matches 19.2 s of draft processing in an 88.87 s session. Guarded processing remained active.

2. Baseline post-opening gate totals 0.604 s passed, 28.636 s mismatched, 32.969 s uncertain. These are audio durations, not verified caller loss. Added packet count, last token and missing samples to the metadata-only report. Node test passed.

3. Only Stop ends the independent audio stream. The client sent 210 consecutive post-reply packets (100.8 s) before a single final flush in the simulated test.

4. Retain isolated provisional mismatches only in the unverified draft. A repeated high-confidence alternate suppresses both crops. The trusted reference, verified transcript and permission rules are unchanged. Eight tests passed.

5. Time-aligned drafts appear in the same live area, then become provisional local rows on a pause or Stop. Normal committed segments supersede overlapping drafts. No local rows enter event or action channels. Node tests passed.

6. python -m benchmarks.continuous_replies processed 114.46 s (one opener, four repetitions of six clips). Nonempty caller turns rose from 16 to 17/17 with 31/69 word edits, 2 deletions and 7 exact first words. Four of eight other clips left one local token each. None authorized. Combined p50/95/99 75/409/561 ms per 480 ms, RTF 0.248. Malda stride 400 guarded streaming unchanged at 42/150 edits, 15 deletions, 0 blank (12 clips). Repeated clips cannot establish a population false accept rate.

7. All four residual tokens were 8–24 ms outside a known other interval. Added 40 ms draft-only margins. Replaying the same 114.46 s retained 17/17 caller replies, 31 edits, 2 deletions, 7 correct first words, 0/8 final bystander captions and 0 permissions for bystanders. Development replay only. P50/95/99 84/453/579 ms per 480 ms batch, RTF 0.282. Catch-up batches, absolute sample offsets and isolated draft state prevent transient request failures ending all future captions. 357 Python and Node client checks passed.

8. Launch python run_live_test.py --classic-mic --port 18285. Same one-click microphone and newest-first reply list. Provisional rows stay local, never grant permission and may include nearby voices before or without reliable attribution. Filter counts are independent of local captions. node benchmarks/test_direct_client.js covered late replies, replacement, removal and Stop. python -m benchmarks.continuous_http ran 114.46 s of public audio in 39.33 s through both live endpoints. Last token at 111.8 s, 16 normal turns. Accelerated replay, not a recording of the user. No production rollout.

## Live wording retention on 18286

1. At ecfa553, a synthetic five-word multilingual result became two single-letter tokens under TurnStream.select. This reproduces a mechanism consistent with the 23.96–26.20 s timeline discrepancy. No private text or audio in tests. One test passed.

2. Session totals showed no missing draft samples. The old report lacked draft history. Added metadata-only counts of draft word count decreases and protected revisions and turns. Counts measure changes, not ASR accuracy. Node baseline passed.

3. Preserve time-aligned provisional words if both lexical length and word count halve on a revision. Keep later words and still apply speaker exclusions. Node tests passed including subsequent speech and ordinary same-length revisions.

4. Compare the two decoder readings of the same screened audio. Keep the multilingual reading when the script mask loses half the words and characters. No change to speaker enrollment, identity thresholds or authorization. Two tests passed.

5. Reconcile provisional replies with sample-aligned drafts and the screened raw reading when the endpoint collapses. Preserve verified turns and honor speaker exclusions. Client regression checks passed.

6. With classic mic and transcript-language matching on, python -m benchmarks.malda_eval --stream --stride 400 gave 42/150 word edits, 15 deletions, 0 blanks on 12 clips. python -m benchmarks.continuous_replies produced 17/17 nonempty caller clips and no final bystander words on 8 clips, 27/69 edits, 4 deletions, 8 exact first words. Earlier replay used different language settings so changes cannot be attributed to this patch. These backend tests do not measure the browser revisions. Combined p50/95/99 79/442/678 ms. No threshold retuning from this small set.

7. Tag browser previews with the current turn ID, keep same-turn readings across sudden shrinkage and isolate the next answer. Binary search limits local comparisons to the relevant time range. 359 Python tests and Node client assertions passed.

8. Run python run_live_test.py --classic-mic --port 18286. Earlier wording is labeled on the row. Turn details preserves the final decoder reading for comparison. Run node benchmarks/test_direct_client.js and python -m benchmarks.continuous_http --port 18286 --quick. Live smoke processed all 18.13 s with two normal turns and the last token at 14.92 s. Original microphone audio and exact draft sequence were unavailable. This does not guarantee word correctness. No merge.
