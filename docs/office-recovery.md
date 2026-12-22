# Recovery after competing speech

The local office demo keeps the confirmed anchors, reference sample, extractor instance and sample clock for the entire session. A conflict does not imply that the stored voice changed.

The endpoint decoder can consume suppressed audio without emitting any card. Previously the next speaker check could still include all the raw audio since the previous card. Between turns the office verifier now advances past idle audio already consumed by the decoder, keeping 200 ms of context after at least 800 ms of progress. Preview attempts also restart. Open turns are never trimmed.

Overlap, conflict, empty recognition or sustained strong suppression arms a one-shot recovery. A successful complete turn cancels it. The demo waits for no open turn and 800 ms of quiet on both aligned channels. It clears the installed VoxLock stream's float32 recurrent h and c arrays in place. This implementation depends on the installed stream layout. It skips incompatible arrays. It never flushes pending samples, switches to raw audio, or derives another enrollment from the conversation. Resets are at least three seconds apart. The engineering trace records the last reset and verification start floor in samples.

The quiet detector uses 40 ms frames below 150 PCM RMS. A loud room can prevent this recovery. Leave a second of quiet after pausing playback. Review the next reply. A readiness prompt means temporary state was cleared, not proof of identity or transcription quality.

Run python -m benchmarks.studio_browser --recovery in the local offline Edge test environment. It injects fictional English speech and competing audio through the browser microphone interface. It checks stream and reference continuity, routing, visible status and three separate returns to speech. The fixture has four-second gaps. It cannot establish real Bengali accuracy, the historical cause of the failure or speaker suppression safety.

The Edge exercise recorded two recovery events and completed all three return turns (10, 1 and 9 words). It routed zero raw samples after activation. A background-only passage falsely completed with 29 words. The mixtures yielded a conflict and a partial review. Capture took 93.1 s and total time was 101.2 s, including about 8.1 s after stop. This run demonstrates recovery in a controlled sequence. It does not isolate which change helped or demonstrate that the old version would have failed the same sequence.
