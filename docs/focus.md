# Caller focus test

## 1. Failure reproduced

Starting point d4415f1 on improve/recover-caller, with 331 tests passing.
No original waveform for the 96.1 s multi-person session was available.
The existing dashboard counted 30.356 s unresolved and 24.632 s mismatched
out of 81.942 s screened. The unscreened opening and silence are outside that
denominator. There is no ground truth for how many of the 54.988 s belonged
to the caller. Do not optimize for a lower total filtered percentage.

The pre-enrolled NOTSOFAR control in benchmarks.focus_panel dropped both a
1.20 s reply and a 0.83 s reply. Across 17 target clips there were 49 errors
and 17 deletions in 153 words. Nine of 16 lexical clips had exact first words.
No other clip passed or was authorized in 34 trials. The baseline independent
reference crops disagreed on these same-speaker probes. New crops of the
opening at 1.5 and 3 s yielded joint scores .293/.366 and .285/.317 for the
two lost probes. These are development examples, not a held-out evaluation.

## 2. Matched baseline

benchmarks.focus_stream replays a natural 5.28 s opening, two bystanders and
four returning replies as one stream, 160 ms packets, 2.5 s pauses, FAQ
context, wideband, automatic language switching, no pacing. The baseline
kept the opening but after the first bystander permanently requested target
selection. It dropped one returning reply. It had 12 errors, 5 deletions
and one exact first word in five caller turns (30 words). Neither bystander
produced a final caption or authorization. Packet p50/95/99 was 3/184/404 ms.
The opening bypassed speaker checks. The existing reference count at end
was zero. The browser and trained telephone verifier use distinct policies.

Pilot criteria before changes: retain the opening, reduce deletions below
5 on the alternating panel, no more than 12 total word errors, no additional
bystander captions or permission, and no loss in exact first words. The
matched multilingual controls must not gain errors in ordinary mode.
A user-selected solo opening is required for the multi-person test. A mono
microphone cannot tell which unknown person is intended on its own.

## 3–5. Buffering, selection and short speech

OpeningBuffer holds up to 7 seconds of original PCM. Two non-overlapping probes
share the worker and a two-second deadline. The first 15 buffer/retry tests
passed. FocusGate requires cross-encoder agreement before returning any
opening audio. Enrollment crops are caption-only and grant no permission.
Thirty-six enrollment/adaptive tests passed. Clean opening speech seeds
existing Sortformer and VoxLock preparation. Confirmed overlap routes away
from unmodified speech. A short reply cannot pass on opening evidence alone.
Sixty gate, turn, short reply and overlap tests passed.

## 6. Initial comparative run

The initial focused stream produced 8/30 errors, 1 deletion, 2 exact first
words, 0 lost caller replies and no bystander output in 2 trials. Two anchors
were ready before the first bystander. The unchanged, preassigned reference
panel regressed to 55/153 errors and 21 deletions with strict rejection of
all supplemental captions. No other clip passed in 34 attempts.
Malda automatic streaming, every 400th Bengali example, regressed to 52/150
errors with two empty openings versus 42/150 with zero blank in ordinary
mode. One pair scored .308, another had 44% estimated overlap in its second
window. A fixed three-second cut also split continuous phrases.
These are failed experiments. The 2-speaker development and 3-speaker
held-out calibration in benchmarks.fusion_ablation again yielded 17/68
wideband impostor accepts and 3/34 genuine rejects for fixed single-pair
fusion at the development cutoff, with approximate EER 14.71%. No tested
alternative met the 1% held-out cap. No deployment cutoffs changed.

## 7. Regression and latency checks

The first revision dropped a short lexical response from the focus panel
because it disabled every supplemental caption path. Restoring the existing
corroborated caption path for longer speech recovered the original 49 errors,
17 deletions, 9 exact first words and 0/34 non-target admissions. Single-anchor
caption rescue remains off. The two failures with fixed references remain.
A clean opening prefix can be rechecked once if the tail fails. Disjoint
ordinary agreement can provide provisional text only. Confirmation still
requires the existing strong checks. Long initial silence now drains with
500 ms of pre-roll and an absolute sample offset.

One of three synthetic two-voice openings passed the initial split check.
FocusGate.check_track now requires Sortformer to find one dominant track
over the complete opening before releasing any part. An unheated run
rejected two genuine openings while the models loaded. The checked launcher
and challenge harness prewarm the networks. Warm Kathbath results were
3/3 solo openings admitted, 3/3 returning voices admitted, 0/6 distractor
clips, 0/3 two-person starts and 0/3 three-person starts admitted. These
are gate checks, not word accuracy. The same-speaker first-word unit test
requires exact PCM equality from the first sample.

| Continuous NOTSOFAR development stream | d4415f1 | Caller focus |
|---|---:|---:|
| Caller turns retained | 4/5 | 5/5 |
| Word deletions | 5/30 | 1/30 |
| WER | 40% | 26.7% |
| Exact first words | 1/5 | 2/5 |
| Bystander final captions / authorized | 0/2, 0/2 | 0/2, 0/2 |
| Packet processing p50 / p95 / p99, ms | 3 / 184 / 404 | 3 / 41 / 388 |

With whole-window tracking, the warm VAANI Malda sample had 50/150 word
errors, 25 deletions, 151/713 character errors and one blank clip versus
42/150, 15, 102/713 and zero blanks in the default mode. The rejected
opening showed multiple tracks and estimated 62% overlap on the whole
probe. The gold data has no target-speaker labels. Whether this was a
false rejection is unknown. An earlier cold run had 63 errors and three
blank clips. The warm packet p50/95/99 was 2/347/1763 ms versus 8/378/1082
in ordinary mode. Initial focus also waits for up to three seconds of
speech plus verification. Raw opening PCM is bounded to 224,000 bytes
excluding short-lived copies and model memory. CPU load affects timing.
The Bengali regression is a reason to keep this feature opt-in. No new
checkpoints or production fusion thresholds were introduced.

## 8. Test site and reproduction

Before: microphone → unverified opening bypass → initial anchor → later
turn verification or prolonged provisional state → decoder → permission.

Focus: caller starts alone → indexed first words → two encoders on each
half plus full-window diarization → provisional text or confirmed profile
→ matched later speech / verified extraction → decoder → separate permission.
Mixed or unclear openings stop the browser trial. A bystander speaking
alone first can still be selected. This is voice selection, not identity
authentication. There is no guarantee against background leakage or first
word ASR errors. The opt-in browser path leaves the trained telephone worker
and the ordinary microphone launcher unchanged.

Implementation map: playback/focus.py (OpeningBuffer and FocusGate),
playback/speech_check.py (SpeakerGuard initialization),
playback/adaptive_caller.py (note_clean and add_clean_audio),
playback/turn_routing.py (TurnStream.feed final diagnostics),
run_live_test.py (main and build_page), playback/mic.js (selection help,
progress, stop/retry and report download). The download contains counters,
up to 128 recent post-opening decisions, sample boundaries and turn status.
It omits audio, words, embeddings and authorization tokens. Tests live in
test_focus.py. No source recording is persisted by this test server.

PowerShell from the sravaani-evidence worktree with the same local fixtures
and paths as caller-validation.md:

```powershell
$env:PYTHONPATH=(Resolve-Path ../language-change-detector/.venv/Lib/site-packages).Path
$env:PYTHONPATH+=";"+(Resolve-Path ../.venv-data/Lib/site-packages).Path
python -m unittest discover -q
node --check playback/mic.js
$env:SRAVAANI_CALLER_FOCUS="off"
python -m benchmarks.focus_panel
python -m benchmarks.focus_stream
python -m benchmarks.malda_eval --stream --stride 400
$env:SRAVAANI_CALLER_FOCUS="on"
python -m benchmarks.focus_panel
python -m benchmarks.focus_stream
python -m benchmarks.focus_challenge
python -m benchmarks.fusion_ablation
python -m benchmarks.malda_eval --stream --stride 400
python run_live_test.py --caller-focus --port 18280 --open
```

The final suite passed 341 tests. For the live test, start only when the
intended caller can speak first alone, then say the actual question. Wait for
focus confirmation before adding another voice. Use Stop microphone and
Download filter report to review the run. The original site remains on 18279.
No merge or production rollout is recommended.

Live HTTP smoke test on 18280: the first caption ended at 5.312 s without
permission. Its display was delayed into the following pause/bystander
interval. All three bystander spans at 7.828–11.592 s were rejected. Caller
replies ended at 15.648 and 18.997 s with permission. A genuine 732 ms
candidate at 3.128–3.860 s was still classified as a mismatch. The first
utterance therefore retained its onset but was not completely preserved.

## Opening retry follow-up

1. Reproduced a 4.3 s rejection with a delayed probe and simulated track veto. The old browser abandoned every opening error. The original check cannot be identified from the screenshot. All 11 test_focus tests passed.

2. Added bounded, audio-free failure diagnostics. All 11 focus tests passed including stage and duration assertions. Comparison baseline is the 18280 run above.

3. Deferred short openings within the original five-second analysis window. Paused pairs remain blocked pending verification. All 12 focus tests passed.

4. Only an explicit retry can rearm a rejected opening. Fresh track checks and absolute sample positions are required. Paused crops require strong agreement. All 13 focus tests passed.

5. Wait for a complete second crop or endpoint. Tests cover paused speech, overlap, handoff and weak agreement with gap masking. All 14 focus tests passed.

6. With the commands above, focus_challenge passed 3/3 solo and 3/3 returning, 0/6 mixtures and 0/6 other voices. focus_stream reproduced 8/30 errors, 1 deletion, 2/5 exact first words and no leakage in two trials. VAANI Malda stride 400 reproduced 50/150 errors, 25 deletions, 1 blank in 12 clips, RTF 0.509, packet p50/95/99 2/315/1735 ms. New python -m benchmarks.focus_pause kept 2/3 same-speaker pairs and 0/6 switches. Third solo failed voice agreement. Six switches from three speakers do not justify threshold relaxation.

7. All 346 unittest discovery checks passed. Retry rides the next audio request without another inference or round trip. Duplicate sequences are idempotent. The streaming panel packet p50/95/99 was 2/37/311 ms. Tail latency remains higher on Malda.

8. Run python run_live_test.py --caller-focus --port 18281 and open http://127.0.0.1:18281/#microphone. After a failed check the microphone stays on and the page sends silence while waiting. Choose Use my next words and repeat the question alone. Stop to download the filter report even if no words passed. Rejected audio cannot be restored. HTTP test with public NOTSOFAR clips held a mixed start (speaker_track, zero preview), accepted a fresh opening ending at 11.312 s without permission, then verified caller turns ending at 21.648 and 24.997 s. The delayed opening appeared during the other speaker interval. No other completed turn appeared. Node syntax and 347 unit tests passed.

## Continuous listening on 18282

1. Reproduced manual lockout with test_retry_requires_explicit_selection_and_fresh_checks. The previous client sent silence until a click. All 16 focus tests passed.

2. python -m benchmarks.focus_continuous held all three mixed starts and all three later turns including the caller. This is a synthetic stress test with both initial participants present equally. Later clips reuse some of the same speech.

3. Preserve the exact suffix received during asynchronous inspection. All 17 focus tests passed.

4. Replaced click-based reset with continuous analysis. Both clean crops must strongly agree after a hold and match the first available opening embedding. It can veto a mismatch but never seeds a trusted profile. All 16 focus tests passed.

5. Initial flush test exposed reanalysis of an already inspected tail. Excluded refined windows. All 17 focus tests then passed including final mixed-prefix masking.

6. focus_continuous now passed later caller audio only and blocked both alternatives and all mixed starts. focus_challenge held 6/6 mixtures and 6/6 others and passed 3/3 solo and 3/3 returning. Small samples cannot establish identity in arbitrary mixtures. No threshold relaxation. Malda initially failed allocation. After retiring idle server 18280, stride 400 scored 50/150 errors, 25 deletions and one blank on 12 clips, RTF 0.492, packet p50/95/99 2/450/1517 ms.

7. Avoided reprocessing inspected tail after prefix refinement and empty VAD calls on stop. All 17 focus tests passed.

8. Use http://127.0.0.1:18282/#microphone and press Start microphone. The selector, conversation preview, solo setup and manual retry are removed in this build. Node syntax and 348 tests passed. Initial HTTP runs timed out under memory pressure. Retired idle manual server 18281. Warm HTTP alternating replay produced an opening caption and two verified returns. The mixed-start HTTP replay continued without a prompt but withheld even the later caller on voice agreement, unlike the offline packetization. Continuous capture does not guarantee a transcript.
