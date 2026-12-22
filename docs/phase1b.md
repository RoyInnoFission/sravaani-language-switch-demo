# Phase 1B · Why did the guarded decoder return so little text?

Parent commit `4cc203106d80bf6834aff3de8679b1f0498cc81c` remains the Phase 1 baseline. This is an offline experiment under benchmarks. No microphone, production ASR, gateway, authorization or model configuration files changed. The [Phase 1 audit](phase01.md) records the environment, model checksums and protocol.

## What was measured

The data owner describes manually extracted patient-side clips. A folder is a session grouping, not an identity label. Only the first ten development folders from the deterministic Phase 1 selection were traversed. No held-out audio was opened. The original chronological order, 8 kHz source and conversion to 16 kHz match Phase 1. A new stream is created at every clip boundary, including a separate empty finish. No missing silence was inferred and no adjacent waveforms were stitched. A/B use the same mixed SraVaani decoder. The streaming arms use paced 160 ms packets, FAQ endpoint, trained telephone guard, preview and unchanged final decoders. Clip lengths refer to the complete recording. Voiced milliseconds are Silero estimates. A test timer interrupts at 875 seconds.

| Arm | Protocol |
|---|---|
| A | Decode the whole recording in memory. Report whether text was nonempty. |
| B | Decode each Silero region separately. Count a clip once if any region yields text. |
| C | Use a fresh automatic caller identity per call. Carry that identity across clips. This already supports two-turn enrollment. |
| D | After human review only, use the first two independently confirmed patient clips at least 1 s long with at least 650 ms of detected evidence. Only remaining confirmed patient clips can be probes. Report any use of future reference audio as oracle lookahead. |
| D* | Unconfirmed sensitivity analysis. Force the two longest eligible clips as a reference pair even if ordinary enrollment would reject it. Exclude both from scoring. Keep the regular verification guard. This deliberately tests bypassing enrollment, including pairs with possible future audio, noise or a different voice. |
| E | Start empty. Freeze the reference throughout each probe clip. After its decision, examine its contiguous window with most VAD support (at most 3 s). Learn only from earlier completed replies for the next clip. Require firm VAD, solo clean evidence, both encoders, voice fraction ≥.45, overlap <.18 and confident overlap <.08. Retain candidates independently of transcript success. Compare with every earlier eligible bank. Freeze the first pair passing both existing enrollment tests. |

E leaves clips below 440 ms voiced unscored for learning. Clean probes of 440 to under 650 ms may contribute a duration-weighted average of normalized vectors in each encoder space. Each pool needs at least 650 ms of support, uses distinct clips and is consumed once. Larger examples remain independent. This is an uncalibrated shadow strategy. It never authorizes assistant delivery. It differs from C in clip selection, time of update and breadth of search as well as accumulation. Its comparison is not an isolated causal estimate of pooling.

## Diagnostic interpretation

* `playback/speech_check.py:338–364` schedules a probe with 800 ms voiced or, after a 125 ms pause, 600 ms before enrollment and 440 ms after. A clip can end before any probe is submitted, or while the worker is busy. Ending a stream does not add a pause.
* `playback/speech_check.py:522–572` filters probe quality, requires at least 650 ms for a trained enrollment example, retains one representative per turn, and checks both raw ECAPA cosine ≥.20 and the learned enrollment limit against a previous turn. Provisional evidence cannot independently release text.
* `playback/speech_check.py:389–428,464–500` checks the reference, mixed speech, overlap, voice activity, duration and the trained reply score. The strict final check can reverse a preliminary foreground decision. A preliminary acceptance is not a verified speaker.
* `playback/telephone_verifier.py:27–83` uses duration-conditioned pair features. `playback/voice_fusion.py` centers the two model vectors before the .4/.6 weighted cosine. The report distinguishes raw ECAPA, centered ECAPA, centered WeSpeaker, joint cosine and learned fusion output. The latter is not a probability. No live score exists when the probe or anchor is absent. D* also stores offline probe scores with a separate flag for durations below the model's 440 ms floor. Never count these as valid verifications.
* The guard sees a transient copy of the last selected candidate in this benchmark only. A rejected draft is retained in a bounded queue until the clip ends, then cleared. Only availability flags survive. No captions, draft strings or recognized words enter the diagnostic files. Draft presence is not evidence of correct content, correct speaker or permission to use that content.

The disjoint clip categories in the aggregate describe the observed path. They do not prove which rejection was correct. For example, no complete two-encoder probe may reflect time, duration, silence, interference or worker delay. A just-enrolled reference can have no earlier pair against which to record the current probe. The strict guard itself can check that new pair. Use the original held reason alongside the stage counts.

## Local review and reproduction

Use the same Python environment as Phase 1 with the ignored local models. In a private listening environment use headphones. Set `$root` to the authorized input folder on this computer.

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONUTF8=1
$env:HF_HUB_OFFLINE=1
$env:OMP_NUM_THREADS=1
python -m benchmarks.phase1b_review $root
python -m benchmarks.phase1b_review $root --listen
python -m benchmarks.phase1b $root
python -m benchmarks.phase1b_summary
python -m unittest discover
```

The local review file covers 19 clips from development groups 2, 4, 6 and 7, chosen for multiple longer clips plus duration variety. It binds labels to the reviewed source contents. A listener identifies speech as patient, other, mixed, no_speech or unknown without viewing predictions. Confirm the patient from independent knowledge of the call, then compare other clips with that voice. Leave uncertainty unknown. The control prompt plays two confirmed references followed by a candidate from a different group. Only an explicit different judgment admits a negative trial. The group boundary alone never creates a negative. With no confirmed controls, false acceptance is undefined.

`.local-demo/phase1b/review.json` and `.local-demo/phase1b/diagnostics.json` are ignored local files. The detailed report records anonymous order keys, available scores, reference and voiced durations, state transitions, holds and draft availability. It contains no audio, word strings or embeddings. Keep both files private. The summary script emits aggregates only. Rerunning the benchmark replaces the detailed report. No new model assets are required.


## Development results

**Dominant observed constraint: obtaining complete evidence in time for strict verification.** Enrollment is also a major bottleneck. This run cannot establish whether the retained or rejected voice belonged to the intended patient. No evidence supports lowering the guard thresholds. See [aggregate results](../benchmarks/phase1b-results.json).

All 46 clips from ten development calls, 100.24 s source audio, completed in 378.06 s. No tuning or replay of the held-out calls. The earlier 39/32/3 result was on a different split. The original Phase 1 development counts reproduced at 29/25/2, although rejection reasons changed. Pending decisions are timing-sensitive. Instrumentation and local load may contribute. C median finalization delay was 337 ms here versus 131 ms in Phase 1 development. Do not extrapolate the pending rate to production.

| Recording length | Clips | Silero activity | A text | B text | C text | C draft only | D* text / eligible probes | E text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <300 ms | 6 | 2 | 6 | 1 | 0 | 2 | 0/3 | 0 |
| 300–499 ms | 7 | 4 | 2 | 1 | 0 | 1 | 0/6 | 0 |
| 500–999 ms | 8 | 8 | 3 | 4 | 0 | 2 | 0/6 | 0 |
| 1–2 s | 14 | 13 | 10 | 9 | 0 | 8 | 0/3 | 0 |
| >2 s | 11 | 11 | 8 | 10 | 2 | 7 | 1/1 | 0 |
| Total | 46 | 38 | 29 | 25 | 2 | 20 | 1/19 | 0 |

### Where the decision stopped

* C had 44 clips without output. Nine never reached a guard decision. Twenty-three reached the guard with no completed dual-encoder probe. Eleven reached it with evidence but never completed enrollment. One reached an established reference and remained unverified. These are mutually exclusive paths. Of the 23 without a full probe, ten had <440 ms offline VAD support, five had 440–599 ms and eight had ≥600 ms. Total VAD time alone does not guarantee a schedulable window.
* Across 41 decisions, 16 were held for insufficient evidence, 12 for a missing reference, seven for a pending check, one for overlap and one for an unverified speaker. Four kept turns came from two clips. The strict check reversed 36 preliminary allowances. This includes decisions without any draft. Those preliminary allowances cannot establish that the guard is too strict.
* Twenty clips had at least one held draft and no committed text. Seven lacked sufficient probe evidence, seven lacked a reference, four were pending, one had overlap and one was unverified. Five of the 20 were shorter than one second. A 21st clip had both a held draft and a committed turn. Availability does not imply the draft was useful.
* C ended two calls enrolled, five provisional and three empty. Only one clip began with a ready reference. Of five complete live probes scored against a previously confirmed pair, four passed the reply model. Median raw ECAPA cosine was .482, centered WeSpeaker .309, joint .299 and trained score 3.369. The sparse and selected sample cannot establish embedding accuracy.
* D has **zero** verified trials and **zero** verified other-speaker controls. D* formed seven forced pairs, of which only two passed the ordinary pair consistency checks. Two failed both tests and three passed ECAPA but failed fusion. Fourteen of 19 disjoint probes used future clips. On the same 19 probes A/B/C/D*/E produced text on 10/7/1/1/0. C and D* had identical output availability on all 19. Eleven D* clips reached the guard without a complete probe. Six had no guard decision. Offline, four of eight duration-supported probes passed the trained score alone. A forced pair of unconfirmed voices cannot establish identity or safety.
* E formed references in three calls and had six later clips with a ready reference. Three were pending, one had insufficient evidence, one was unverified and one had no decision. Of six candidate comparisons, three passed, two failed fusion alone and one failed both tests. Four clean clips qualified for short pooling, but no pooled bank reached comparison. Evidence accumulation did not recover text here. The specific effect of combining several short replies remains unresolved.
* The enrollment decision threshold is 1.21 alongside the .20 ECAPA floor. The reply thresholds are 3.12 below 1.5 s and 1.43 otherwise. Different score scales cannot be compared directly. Region-only decoding lost eight raw nonempty outputs and gained four. Six raw nonempty clips had no Silero region. VAD merits special attention below 300 ms. No transcript labels support a claim about which changes were correct.

**Decision for Phase 2.** First confirm patient identity and negative controls, then measure completed-versus-pending probes with the same input and a bounded wait in shadow mode. Test whether a later reference can verify an earlier held draft without self-enrollment. Require independent speech and reference labels and report false accepts separately before any authorization change. Keep all provisional content isolated from actions. No production changes or Phase 2 work were performed.

Validation included 269 passing Python tests, including ten new software tests. Timing, duration and counts are diagnostic. WER, true speaker acceptance and rejection, and other-speaker safety are unmeasured.
