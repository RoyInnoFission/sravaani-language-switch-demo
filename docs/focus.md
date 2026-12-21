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
