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
