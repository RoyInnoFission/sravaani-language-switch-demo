# Caller recovery validation log

## Phase 1 · Reproduction

GitHub fix/segment-caller-evidence and the microphone checkout both pointed at
731b5d7361b15d2e13311f9d9f26b3446712e668. A separate worktree preserves ten
modified and three untracked files in the original checkout. The other remote
snapshot a15f294 omits the adaptive gate. The unmodified suite passed 319 tests.

The 30.9 s source was unavailable. Running benchmarks.provisional_case against
the archived gate reproduced four visible provisional turns, zero learned
examples and a final .365/.351/.357 comparison using synthetic embeddings
and assumed 55% activity. This satisfies the caption path but misses the 60%
learning floor. The reported cosine alone does not explain non-confirmation.
The baseline even reported 1.0 for an anchor just added. A short or unclean
span was separately classified short or uncertain.

## Phase 2 · Frozen controls

The launcher selects adaptive wideband filtering, first reply and segment gate,
with isolated caller audio and attributed ASR off. The telephone worker selects
trained fusion when adaptive mode is requested. No assumption of a separate
caller channel is safe from a mixed mono request. The model manifest is
assets/microphone-models.json. All files passed verify_microphone.py.
TurnModel uses 16 kHz PCM, Silero thresholds .38/.16, CPU ONNX and up to four
ASR threads. ECAPA (192) and WeSpeaker (256, 80-bin log mel, 25 ms/10 ms)
are individually normalized and scaled by sqrt(.4) and sqrt(.6). The browser
uses raw joint cosine, with no telephone centering. Wideband ordinary / strong
joint floors are .23/.31 below one second and .27/.36 otherwise, with independent
encoder checks. These are retained. An adaptive job expires in two seconds.
The opening probe is at most 1.5 s. Explicit gating happens before TurnStream
decodes. The original gate replaced failed ranges with silence and passed that
signal to both the decoder and SilenceTracker.

Pilot gates set before comparing outputs: fewer than 49 busy deletions,
at most 16 normal deletions, zero of 14 other clips admitted and gate RTF below
.35. Require no added word errors or blank clips in the paired language controls.
No production SLA or acceptable population leakage margin was supplied.
The 127-word English test uses two NOTSOFAR speakers with two enrollment clips
each, 14 target and 14 reciprocal non-target trials. Busy injects a single
failed admission on the first job of every clip. Neither busy nor normal
represents a complete browser call. All ASR metrics use minimum edit distance,
preferring fewer deletions on ties. CER excludes spaces.

VAANI Malda source: [cleaned subset](https://huggingface.co/datasets/abar-uwc/vaani-westbengal_malda-cleaned)
derived from [IISc–ARTPARK Project VAANI](https://huggingface.co/datasets/ARTPARK-IISc/Vaani).
The download script pins revision and SHA-256. An early run failed on the
unfinished second file. A second stopped on a Bengali-only assertion. Inspection
found 4,616 Bengali, 113 Hindi and 8 Marathi examples. Select Bengali first,
then take every 100th for forced Bengali CTC and every 400th for auto-language
streaming starting at zero. Each stream starts with no reference. Compare
identical clips with NFC normalization, preserving combining marks and deleting
punctuation from scoring. No explicit speaker field is present, so these are
ASR checks only. SLR104 Hindi uses every tenth case in the existing local panel.
