# Experimental caller segment gate

Keep disabled for production. The replay missed both draft latency targets, lost some genuine speech and exposed a no-gap boundary error. No consented recording of the reported two-person exchange was identified.

## Private streaming recognition and speaker attribution

The optional ASR demo runs with SRAVAANI_SEGMENT_GATE=on, SRAVAANI_FIRST_REPLY=on and SRAVAANI_ATTRIBUTED_ASR=on. Start run_live_test.py --port 18269. Use Filter other voices to test recognition alone or Conversation preview to request local replies. Unset SRAVAANI_ATTRIBUTED_ASR and restart for the previous audio-first filter. No production telephone changes are required.

The first foreground reply keeps the provisional policy described below. After the first detected pause with a submitted opening sample, further speech is checked even if the endpoint policy is still waiting. On subsequent VAD segments the speaker worker and local mixed-script CTC recognizer use the same sample interval. The recognizer estimates a time for each token and keeps the result in one private slot until the decision. A match can supply a caller draft. A mismatch, timeout, busy worker or mismatched interval erases the private result. Only counters are added to the response. Hover over Caller voice to see private decode and discard counts. Discards include enrollment hypotheses, so they are not a count of background speakers.

The private pass has no access to language history, reply selection, word biasing, playback decisions or dialogue. Recognition scores are reused only for exact caller intervals. Caller PCM and equal-duration silence for rejected intervals go to the existing context-aware decoder for final text and endpoint decisions. This costs extra CPU when the final decode needs different context. Marginal provisional windows can still enter a private confirmation turn. Clearly different windows are removed before that turn is scored. No private candidate strings, scores or audio are written to disk by this path.

This provides caller versus non-caller attribution at segment resolution. It cannot identify individual colleagues or separate simultaneous voices. A change without a detected boundary, especially during the provisional opening, can still leak. Token centers are approximate and are never used to excuse a mixed speaker window. The existing overlap checks remain active. The isolation trial is separate.

Run python -B -m unittest test_segment_gate.AttributionTests for synthetic checks. Run python -B -m benchmarks.first_reply .local-demo/multispeaker-holdout --port 18269 for the paced two-reader HTTP check. The benchmark prints status and numeric counters only.

On one six-clip replay, A received four finals and B received zero drafts and zero finals in two appearances. The private path processed five segments after the provisional opening and discarded three private paths, including confirmation. First draft was 844 ms. First final was 2235 ms and the slowest final was 4532 ms from its clip start. The two post-confirmation A drafts arrived at 1516 and 1578 ms. These timings include VAD, ASR, endpointing and buffering, as applicable. They do not include speech synthesis. This is a small development check with repeated excerpts, not a production accuracy or latency guarantee.

Run the same command with --handoffs for back-to-back splices. For confirmed callers, windows of at least 800 ms also receive two 400 ms checks. When one edge is strong (joint similarity at least 0.50 to an anchor) and the other weak (below 0.23 to both), discard the mixed token path and independently verify the stronger edge before decoding it again. These experimental thresholds come from the development replay. This adds CPU work and can truncate genuine speech.

On a 600 ms A, 350 ms silence, 600 ms B, 350 ms silence, 600 ms A splice, both caller portions produced finals and the middle path was discarded. With the same clips and zero silence the initial implementation matched both mixed windows. The edge check erased both mixed paths, but only the first 400 ms of 1200 ms labeled caller audio survived. A returning caller can be lost. No word-level accuracy or reliable suppression guarantee follows from this result.

## Fragment scoring update for the progressive microphone profile

The first reply stays immediate. Enrollment now skips a too-short onset and looks for the first usable contiguous region. A pending clean opening result may finish while the assistant speaks. The gate tracks playback through buffered audio so that samples captured during playback cannot become new enrollment evidence when a job finishes later. The browser already requests echo cancellation. A replay tagged as playback remained excluded, then the identical public clip confirmed the caller when replayed without the tag. This does not measure actual room echo.

For multiple clean fragments with an opening reference of at least 800 ms, the original independent match path is supplemented by a mean joint score of at least 0.34. Every fragment must still reach 0.22 joint, 0.10 ECAPA and 0.16 WeSpeaker on this path. A single weak fragment cannot qualify alone. Up to two additional mutually consistent examples from confirmation may support the original pair, without learning from later uncertain replies. The display distinguishes inconclusive checks from low scores and lists the fragment comparisons. A score of 0.159 still cannot qualify on its own.

Run python -B -m benchmarks.fragment_pairs .local-demo/multispeaker-holdout. This compares a one-second anchor with 1600 ms and 1216 ms fragments from another file, using four public readers. Same-reader passes increased from 14/24 to 19/24. Different-reader passes were 0/108 for both. A trial using a mean cutoff of 0.31 passed 21/24 and 4/108 respectively. These are tuning comparisons on reused speakers, not independent accuracy estimates.

On the local HTTP benchmark below, all four A clips produced finals. Neither B clip produced a draft or final. The opening draft arrived at 859 ms and the first final at 2453 ms from clip start. One later A final took 4641 ms. The demo remains experimental and has not met low-latency release requirements.

## Provisional opening reply in the ASR demo

Set SRAVAANI_FIRST_REPLY=on and SRAVAANI_SEGMENT_GATE=on before starting run_live_test.py --port 18265. The launcher selects Conversation preview. The local reply service described in the README must be running on loopback port 17866. Filter other voices uses the same first-turn policy without requesting a conversation response. Unset SRAVAANI_FIRST_REPLY and restart to restore private enrollment.

The first foreground turn goes directly to streaming ASR. The first contiguous speech region supplies up to one second of independent speaker evidence in the background. Captions can appear before a speaker result. The first completed reply still waits for the normal ASR endpoint, never for enrollment. The first_reply decision records voice_match=false. A clean sample can become provisional even if its future finishes after the endpoint. Stale or mixed evidence is ignored. A conflicting second speaker cannot take over the provisional microphone reference. Playback cannot use the opening exception. New audio in the same packet after the endpoint goes back through the normal gate.

This assumes the caller speaks first. Another voice at startup or in the same opening turn can reach the assistant. No identity or medical action may rely on this provisional decision. If the opening is too brief for a reliable sample, later speech may still require confirmation. Restart the microphone if the wrong person speaks first. Conversation preview sends completed text to the local reply service and attempts automatic playback only with an installed matching local browser voice.

Run python -B -m benchmarks.first_reply .local-demo/multispeaker-holdout against an idle demo. Six public 600 ms crops separated by 5 seconds of silence exercise A, B, A, A, B, A. The two B clips repeat the same excerpt. The final A repeats the opening. The benchmark prints timing, statuses and aggregate private-pass counters only. This is paced HTTP replay and does not exercise a physical microphone or browser speech synthesis.

## Short-reply microphone update (without the opening exception)

With SRAVAANI_SEGMENT_GATE=on, run_live_test.py now uses uncentered wideband ECAPA and WeSpeaker. The telephone worker retains its trained profile. Restart without the flag to roll back. The original measurements below describe a4f04b6 and do not validate this revision.

A VAD region can be checked from 320 ms. Longer uninterrupted enrollment regions can use up to 1600 ms. A pause ends a sample early. The first clean sample stays private. Every window of a confirming reply must agree with a previous turn. The confirming reply can be kept. Two samples both shorter than 500 ms require another independent confirmation. A clean mismatch replaces the provisional sample and is held. An internally inconsistent turn cannot replace it. Already confirmed anchors stay fixed. The UI distinguishes a pending reference, inconsistent windows, different samples, very short replies and unavailable checks. Pre-decoder discards are shown as voice hints and do not count as transcript turns.

The microphone comparison requires raw cosine at least 0.10, independent WeSpeaker cosine at least 0.25 and weighted cosine at least 0.30 to 0.43 depending on the shorter sample. After enrollment one anchor needs full agreement and the other can support it at 0.05 less weighted cosine. Playback keeps stricter checks. These experimental values require independent evaluation. Do not use voice similarity as patient authentication. If the first reply contains important information, ask for it again after confirmation.

Run python -B -m benchmarks.short_enrollment .local-demo/multispeaker-holdout 16000 and repeat with 32000. These are crop offsets in samples. Use SRAVAANI_CALLER_FUSION=wideband with the gate flag for benchmarks.replay_segments. The first benchmark uses four public readers, three files each and two offsets. Counts below are per-pair comparisons before VAD and any third confirmation. Offsets share speakers, and the first set informed tuning.

| Crop | Same reader passing out of 24 | Different readers passing out of 108 |
|---|---:|---:|
|350 ms|4|1|
|450 ms|8|1|
|600 ms|14|0|
|800 ms|16|0|
|1000 ms|17|0|
|1500 ms|18|0|

The two short false matches motivated the third confirmation. Synthetic tests cover that rule. Its live accuracy is unknown. Lowering raw ECAPA alone from 0.20 to 0.10 at 450 ms increased cross-reader matches from 14 to 49 of 108. On the local HTTP path, five 600 ms excerpts in 250 ms packets with silence padding produced a held first sample, kept confirmation, kept caller, suppressed other reader and kept returning caller. The last clip repeated the first. No live patient audio, actual yes/no recognition, independent calibration, production telephone or latency certification is implied.

## Original experiment at a4f04b6

### Reproduction and scope

Baseline main 428cfb8fd5d67ef17dd27de426c63111cacbcc28. In test_segment_gate.SegmentTests.test_tail, A ends at 1.000 s, B starts at 1.350 s and stop occurs at 1.800 s. Before the change SpeakerGuard.observe had only checked through 1.000 s. Both suppress_preview and decision allowed the extended turn. The test failed before implementation. With the flag on, the second 450 ms probe fails and the decoder gets A followed by 800 ms of zeros. This is synthetic evidence of a backend release error independent of browser rendering.

* playback/speech_check.py collects one job at a time. Baseline checks up to 3 s after 800 ms voiced or, after 125 ms quiet, 600 ms for enrollment or 440 ms for a known caller. Progress must be 1 s or 500 ms paused. A busy slot, late result or smaller increment can leave just an old match. corroborated searches all evidence. The early embedding lacks overlap evidence. Playback uses a separate decision but can also see earlier evidence.
* playback/turn_routing.py limits probes at candidate pauses, then can extend them after pause_boundary. The optional change path requires 380–999 ms quiet, at least 1 s preceding speech, 2 s elapsed and 900 ms right context. Tentative regions, playback at startup, fields and short-answer mode limit it. Normal contextual endpointing, capacity rollover and stop are separate. Baseline ASR, cached pause candidates and language decisions see the input before final speaker selection. mic.js shows live_preview and dispatches kept finals. Clearing a draft cannot undo that exposure.
* run_live_test.py sets required matching, trained fusion and isolation off. mic.js needs language detection and Filter other voices. Direct, observe and fixed-language paths do not enforce this protection. The isolation trial can explicitly select extraction. voicebot_worker.py selects the caller track and reuses identity by call ID. No call ID means no guard. Use a unique call ID per caller. A fresh player session resets identity.
* Models.inspect_guard combines ECAPA and WeSpeaker using telephone_mean.npy in trained mode. voice_fusion.combine marks this as telephone based on the calibration, regardless of physical microphone. telephone_verifier accepts a trained score without raw agreement outside playback. The microphone therefore exercises telephone scoring. Actual phone transport, codec and stereo channels were not replayed.

## Experiment

Set SRAVAANI_SEGMENT_GATE=on before launching run_live_test.py. It requires strict matching without active extraction. Unset it and restart to roll back. SRAVAANI_SEGMENT_TRACE=on emits local JSON metadata on stderr with monotonic seconds, random stream ID, input turn, absolute 16 kHz ranges, scores, speech fraction, overlap, queue submission, completion, resolution, decoder permission and output spans. Input turn is the turn at submission, which can differ from output IDs in batched packets. Preview context is an upper bound. Keep logs private. No audio, text or vectors in this trace.

SegmentGate filters before silence tracking, CTC, cached readings, language, preview, interruption and final events. It resolves one non-overlapping VAD range at a time, up to one second. Unresolved audio stays private. After three seconds of backlog it forces resolution. The async deadline is 1.2 s with a shared 250 ms flush wait budget. Busy, expired, short, mixed or unmatched intervals become equal-length silence. Only the pending future may release its own immutable prefix. Late results cannot mutate a later segment. The last 128 accepted ranges supply evidence. No full-call re-decode. A trained match with both original anchor scores below the existing 0.30 other-speaker cutoff is held. This disagreement rule needs independent calibration.

Enrollment turns remain private, including the confirmation turn. Inconsistent windows are excluded from enrollment. Fixed anchors do not adapt. Two consistent samples establish a repeated speaker, not proof of caller intent. Ask A alone for two brief clean phrases separated by clear pauses. Restart if the wrong person enrolled. A local HTTP check with 1.375 s excerpts and 5 s of padding returned reference_required, reference_ready and two caller_match finals. Longer excerpts with 2 s padding did not reliably enroll.

## Measurements

Run from the repository root with dependencies installed. The replay expects the four public Kathbath WAVs named in the script. It prints counts and scores only.

    python -B -m unittest discover
    python -B -m unittest test_segment_gate
    python -B -m benchmarks.replay_segments .local-demo/multispeaker-holdout
    $env:SRAVAANI_SEGMENT_GATE='on'
    python -B -m benchmarks.replay_segments .local-demo/multispeaker-holdout

255 tests passed. Synthetic sample labels cover 12 gaps from 0 to 5000 ms × 3 packet sizes × 3 middle conditions. All 36 A–B–A inputs removed every B sample and all 108 preserved exact expected PCM. No-gap changes here align with window edges. A mocked TurnStream also checked A preview, final, blocked B and A return. These checks do not measure acoustic recognition.

Real-time paced 200 ms packets on the same CPU, one run per condition per profile, no live microphone. A is public reader 647 with two distinct forced clean anchors and B is reader 834. A single pair is insufficient for calibration. Times are ms from stream start, including buffering. Each cell shows baseline / candidate. Endpoint is the last reported input boundary. Final is wall time to the last returned transcript. Word counts are totals, not WER.

| Splice | First draft | Endpoint | Final | Words | CPU seconds | Wall RTF |
|---|---:|---:|---:|---:|---:|---:|
| A, cold |2172 / 2703|5026 / 5112|13719 / 8359|9 / 9|32.02 / 19.20|2.120 / 1.291|
| ABA 350 ms |2468 / 2735|5796 / 5896|6265 / 7407|11 / 8|25.25 / 17.12|1 / 1.033|
| A silence A |1625 / 2828|5650 / 5266|7032 / 6797|9 / 8|16.86 / 10.59|1.001 / 1.003|
| AAA 350 ms |1640 / 2984|5794 / 5266|6750 / 6859|9 / 8|32.19 / 10.53|1.002 / 1|
| B after close |2516 / 2781|8346 / 7986|11156 / 9328|11 / 9|42.66 / 11.56|1.178 / 1|
| A 600 ms |— / —|2180 / 2212|2219 / 2407|1 / 1|8.98 / 7.09|1.003 / 1.004|
| B only |2391 / —|4000 / —|4625 / —|5 / 0|9.47 / 0.53|1.156 / 1|
| ABA no gap |2032 / 2797|5026 / 5456|6282 / 5797|11 / 8|25.19 / 12.78|1.002 / 1|

Paired candidate minus baseline p50/p95/p99 in ms using linear interpolation. Draft +648/+1309/+1337 (6 pairs), endpoint +32/+331/+410 and last final −235/+856/+1085 (7 pairs). CPU time sums across threads. RTF includes paced waiting. Cold loading, changing turn counts, reduced audio and scheduling make speedups inconclusive. A first attempt timed out twice on ABA. Limiting BLAS during filtering and allowing longer asynchronous completion restored the prefix. Waiting for a full probe still delays drafts. AAA split into two turns and lost two short pieces. The 600 ms reply survived both profiles but neither showed a draft.

B-only draft and final leakage each went from 1/1 to 0/1. In the 350 ms ABA run the 2560–3456 ms probe was held. No-gap A's second accepted range extended to 2128 ms, 128 ms into B's clip. Clip boundaries include possible silence. Mixed word attribution, erased draft contents, SSE, dialogue delivery, false barge-ins, actual audible response, memory, speaker-independent false rejection and WER remain unmeasured. No claim of zero real leakage. Similar voices, live noise, prolonged calls, overlap, bilingual short replies and telephone audio need labeled validation. Existing pause targets remain 200/450/800/1000 ms with pace adaptation. The symptom endpoint alone consumes one second before ASR or playback.

ECAPA cosine to first A anchor for A-only 2 s, B-only 1 s, A 2 s plus B 500 ms and B-only 500 ms was 0.541, 0.069, 0.497 and −0.097. Baseline trained qualification was yes, yes, yes and no. This independently demonstrates a false score and dilution with clean anchors. It cannot diagnose the original enrollment.

## Alternatives

* [SpeechBrain verification](https://speechbrain.readthedocs.io/en/latest/API/speechbrain.inference.speaker.html) compares utterances. Reusing the current embeddings is low integration cost but requires enough new speech and cannot label individual words.
* [pyannote.audio](https://github.com/pyannote/pyannote-audio) supports local change and overlap detection. Reusing segmentation avoids another encoder, but short changes can be missed. [NeMo streaming diarization](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/models.html) adds ongoing speaker tracking and context. Labels still need binding to A. [Azure real-time diarization](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/get-started-stt-diarization) illustrates speaker labels in streaming results without establishing caller authority.
* [Target-speaker VAD](https://arxiv.org/abs/2005.07272) could localize activity using enrolled profiles at extra continuous inference cost. [SpEx](https://arxiv.org/abs/2004.08326) estimates a waveform, adding reconstruction work and potential distortion. Neither CPU cost nor accuracy transfers directly to this hardware. The [existing local panel](GOLD-EVAL-2026-12-18.md) found filter vs isolation other-speaker acceptance 10/12 vs 11/12 and overlap WER 62.5% vs 86.11%. No new isolation benchmark or heavier model in this experiment.
