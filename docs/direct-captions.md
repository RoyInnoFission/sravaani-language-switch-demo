
## Live captions independent of speaker verification

1. At b32a8d8, TurnStream.feed replaces original audio with gate output before the browser decoder sees it. The 18.93 s report recorded six failures, zero passed samples and no references. Only the final duration failure is known. Reproduced the zero-output mechanism with synthetic short regions. Telephone worker has no browser preview. One regression test passed.

2. python -m benchmarks.direct_caption on NOTSOFAR measured 6 edits and 5 deletions in 21 reference caller words, 0/2 exact first words, 0/1 bystander turns admitted or authorized. Mixed opening has no reference and is counted separately from caller words. Guarded packet p50/95/99 was 2/161/782 ms. The caller clip repeats the clean source of the mixture. MEASURE_DRAFT enables the phase 3 comparison.

3. Added original-sample ASR with time-indexed revisions, a six-second rolling boundary and explicit release at stop. Both direct tests passed, including sample zero and long input.

4. Isolated provisional decoding from the speaker lock and reference updates. Only a guarded focus browser session creates a draft. No draft can seed a reference, enter events or receive a receipt. Three tests passed including a locked verifier and replay.

5. Added sample-aligned exclusions for confident other, competing voice and playback decisions. Unknown overlap stays provisional. Quiet packets seal short replies and Stop flushes partial packets. Five direct tests passed.
