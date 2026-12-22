# Phase 2B · Isolated speaker verification

Parent `2909f6863deca3974c891c093965229fb0d287a5`. This offline branch does not change any application runtime, model, calibration artifact or threshold. It runs two CPU speaker encoders, existing Silero for estimated speech support and the local telephone scoring functions. It calls only the pure region postprocessor from turn routing. No ASR decoding, turn-completion inference, voice extraction, diarization, separation, authorization, or assistant delivery is performed.

## Cohort and privacy

The Phase 1 development selection is fixed at 46 original recordings from the first ten ranked calls. The generator stops before visiting held-out call contents. The original local review is checked against a digest of its audio. An additional listening panel covers the remaining 27 recordings only, without predictions or inferred identity labels. The listener confirms patient membership independently within each group and explicitly judges different-speaker comparisons of two anchors and a query. Unknown, mixed, employee and non-speech labels do not enter scoring. Different folders alone supply no negative evidence. Multiple groups might share a patient.

The original and expanded runs overlap. Do not sum them. The larger panel includes the original recordings and is descriptive development data. Nothing from this experiment may be treated as independent test evidence. Local ordinal keys, labels and scores must remain outside Git. Encoder vectors exist in memory only. Use private headphones for supervised review. No external service is involved.

## Reproduce locally

From this ASR worktree in PowerShell, set $root to the authorized telephone input folder. Use the existing ignored model directory and the same dependency environment as Phase 2A. The script checks Phase 1 hashes of both speaker encoders' ONNX files, telephone centering and verifier parameters and Silero before inference.

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONUTF8=1
$env:HF_HUB_OFFLINE=1
$env:OMP_NUM_THREADS=1
python -m benchmarks.phase2b $root
python -m benchmarks.phase2b_report
python -m benchmarks.phase2b_review $root --listen
python -m benchmarks.phase2b $root --extended
python -m benchmarks.phase2b_short $root
python -m benchmarks.phase2b --repeat $root
python -m benchmarks.phase2b_report --extended
python -m unittest discover
```

Run the listening step only for missing labels. The extended experiment requires the reviewed additions for expanded coverage. A completed panel need not be replayed to regenerate a Markdown report. Initial outputs are scores.json and scores.md, expanded outputs are extended.json and extended.md in .local-demo/phase2b. The short-reference supplement writes short.md. The optional repeat writes repeat.json, checks the source selection and compares the scalar trial records with extended.json. Only completed runs replace local score files. Use the recorded elapsed times to stay within the aggregate runtime cap, as individual command watchdogs only guard their own process. For an exact rollback from a clean checkout use `git switch --detach 2909f6863deca3974c891c093965229fb0d287a5`.

## Trial definitions

* Unique pairs use every combination of two separately recorded confirmed patient replies in a reviewed group. Each explicit different-speaker comparison supports two individual anchor-to-probe comparisons. Repeated pairs are deduplicated. Identical converted recordings abort the run. Every probe has a different source key from both anchors, including all controlled crops. This guards against self-comparison, but without original call timestamps it cannot exclude partially duplicated content in separately segmented WAV files.
* The natural-source comparison keeps the full original duration as metadata. Up to 3 s of real contiguous PCM with the greatest estimated speech support enters each encoder. This cap matches the speaker guard. Longer files contribute a window, never a stitched speech track. Whole-source Silero masks supply duration estimates, including possible weak regions. They are not human speech boundaries. No VAD gain reaches the encoders.
* Use the first two chronological patient sources with ≥650 ms estimated speech as references. All remaining patient sources are disjoint probes. Only explicitly reviewed negative triples are eligible, with the same duration floor on both references. Reference choice is frozen before comparison. Some probes precede enrollment, so this is an offline diagnostic. There is no update from a probe. Unlike Phase 2A, no pyannote quality test is applied here. Reviewed telephone recordings may still contain interference.
* For D, report the existing pair checks (raw ECAPA ≥.20 and trained enrollment score ≥1.21) separately from the reply score. Do not silently condition score distributions on successful enrollment. Exclude probes below 440 ms estimated speech from error denominators. The trained reply limit is 3.12 below 1.5 s of voiced evidence, otherwise 1.43. A passing score is not live authorization. Below-floor scores are shown for diagnosis only. The trained duration feature saturates at its 440 ms lower bound. No independent operating threshold was specified for other score spaces.
* Controlled crops use 200, 300, 500, 650, 800, 1000, 1500, 2000 and 3000 ms **waveform** lengths. From strictly longer clips take the earliest contiguous span maximizing speech-mask support. Record actual mask count as a separate estimate. No repetition or time stretching. Crops within a probe are correlated, including the 3 s crop that can equal its capped natural input. The fixed-source table restricts every duration to the same original sources longer than 3 s. Other duration bins may have different speakers. Natural replies are analyzed separately.

## Score definitions

| Arm | Statistic |
|---|---|
| A | Raw L2-normalized ECAPA cosine, arithmetic mean over two anchors |
| B | Raw L2-normalized WeSpeaker cosine, arithmetic mean over two anchors |
| C | Remove the telephone offset per model, normalize independently, then .4 × ECAPA cosine + .6 × WeSpeaker cosine. Average across anchors. This is the unshifted joint cosine, before the live anchor similarity offset. |
| D | Existing trained verifier on two separate references, a query and its supported sample duration. A real score, not a probability. |
| E | Average centered reference vectors by detected duration, independently renormalize the ECAPA and WeSpeaker halves and restore .4/.6 weights. |
| F | Preserve both reference scores and report their minimum as conservative agreement. No new threshold. |
| G | Use speech occupancy times the fraction of non-saturated samples as a fixed reference weight, then the same normalization as E. This heuristic is not a validated quality estimator. |
| H | Withheld. Too few independent confirmed negative speakers and no separate speaker-disjoint data for calibration and assessment. |

Medians, extrema and medians of reference-group medians are descriptive. Medians across groups give equal weight to each represented reference group, not to each independent human. No EER, minDCF, binomial interval or fitted threshold is justified by a few correlated groups. In particular, zero observed false accepts does not imply zero risk.

### Short-reference experiment

The query remains unchanged. Two separate, reviewed patient recordings supply same-length crops. Compare the first alone, normalized duration-weighted embedding averaging, separate-anchor agreement and an experimental stack of independently mean-normalized filterbank frames before encoder inference. The stack creates an artificial neural context boundary. It never splices patient PCM or posits continuous dialogue. This is a sensitivity study only. None of these short-reference results bypass the enrollment minimum or enter an assistant session.

The separate natural short-support supplement uses the first two independently confirmed recordings with 0–650 ms of estimated speech (exclusive) and the first disjoint longer same-patient query. It reports single-anchor, centroid and artificial feature-stack scores only. Whole recordings may be longer than 650 ms because speech support excludes VAD gaps. This is not a sufficient sample of naturally brief patient utterances to assert stable enrollment.

The earlier progressive learner required clean clips ≥440 ms before accumulating short support and two agreeing, disjoint banks. On its original development panel no short pool reached comparison. A reference became available for only six later clips. Three were pending, one had insufficient voice evidence, one lacked a decision and one was unverified. That experiment could not determine whether pooling is beneficial. Phase 2B examines embedding behavior separately from these scheduling and delivery effects.

## Frontend audit

The PCM reader validates 8 kHz mono PCM16 and double-rate polyphase interpolation, rounding and saturating once to PCM16. Inputs are scaled by 32768. An explicit recomputation checks sample count, alignment and clipping. Kaiser β 8.6 versus the default β 5 is a paired sensitivity diagnostic at identical source bounds, with unchanged centering and verifier weights. Neither interpolation can reconstruct missing wideband frequencies. There is no native 16 kHz control of the same telephone utterance.

In playback/speech_check.py, ECAPA takes centered 400-sample Hamming frames at 160-sample steps, zero padding, 80 log-power mel channels, an 80 dB floor relative to the maximum, and utterance mean subtraction. In playback/voice_fusion.py, WeSpeaker takes unpadded 400-sample frames, DC removal, pre-emphasis, PCM scale, a 512-point FFT and 80 natural-log mel channels with utterance mean subtraction. Both use single-thread CPU ONNX. The two frontends are intentionally different. Checks cover finite tensors, mean residuals, 192/256 dimensions, unit vector norms and the two centered joint components. Passing local checks does not prove exact agreement with original training pipelines. External golden frontends and handset/channel controls are still needed. The alternative filter test changes reference and query preprocessing together and does not justify changing it in service.

Latency includes feature extraction and normalization per unique model input, not warm-up isolation, the VAD, overlapping-window cache hits, feature stacks, file I/O or verifier scoring. Whole-run CPU time and peak working set include imports after timing starts, model loads, control processing, stored PCM and diagnostics. Shared laptop load and differing durations can change percentiles.
