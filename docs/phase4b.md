# Phase 4B • local human microphone laboratory

Use the existing offline ASR environment from the worktree root. The following
example locates the sibling environment on the development computer.

~~~powershell
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --lab --port 18254 --open
~~~

Open http://127.0.0.1:18254/#microphone in Edge or Chrome. Stop a foreground
server with Ctrl+C. The normal launcher without --lab keeps its original settings.
The laboratory uses the same microphone page, AudioWorklet, model loader and
loopback HTTP transport. It replaces the conversation interface and rejects
dialogue requests. No turn can book an appointment or trigger an assistant.

## One controlled comparison

1. Get consent from everyone present and use fictional details. Select a scenario,
   C, and the appropriate reply context. Open diagnostics. Click Start microphone.
2. Speak, pause naturally, and stop after the last endpoint. Mark each reply or
   held event. Write an optional expected utterance independently. Save before
   changing sessions. Edited ratings append another entry. The summary uses the
   last saved entry per session and turn.
3. For comparisons, enable the consent checkbox before the original run.
   After stopping, select E, then replay. Repeat with F. Compare the first
   replies, later matches, overlapping turns and quiet syllables. Enrollment
   starts from scratch each time. Background-first runs can enroll the wrong person.
4. Compare B with C, then turn Smart Turn off in C. Check clipped endings and
   unnecessary waits. Compare C against D on the same original take. Adjust
   one control at a time. Do not compare configurations recorded with different
   browser processing as a paired sample.
5. Forget the take when done. Closing or refreshing the tab also discards it.
   A take lasts up to three minutes. No PCM is written to disk. Playback here
   means reprocessing the original worklet samples with identical packet boundaries
   and real-time pacing. It does not play sound through the speakers. A backlog
   above 30 seconds cancels the run. Starting another session replaces the cards.
   Inactive finished sessions expire after an hour.
6. Run `python -m benchmarks.phase4b_summary` for local observation counts.
   Only explicit saves append to the ignored .local-demo/phase4b/observations.jsonl
   file. It contains sensitive recognized and expected text, model settings,
   take and session identifiers, UTC times, scalar diagnostics and labels.
   Keep this file private. No reference approval, WER or population inference
   follows from a subjective rating. A different number of turns on identical
   input can indicate different segmentation. Use sample times to align replies.

## Presets

|Mode|Default behavior|
|---|---|
|A|Raw mixed SraVaani CTC, incremental previews, stop or 15 s safety boundary|
|B|Same decoder on Silero v6 regions, 600 ms trailing silence or A's safety limit|
|C|Silero, SraVaani, existing adaptive rules with Smart Turn v3.2 when eligible|
|D|C with the rejected 180 Hz high-pass ablation|
|E|C with asynchronous conditional speaker evidence and visible held text|
|F|Original strict guarded TurnStream with trained fusion and no isolation by default|

A/B are mixed decoder controls. They lack a routing model and independent speaker
decisions. C–F expose language tracking, fixed versus adaptive timing, optional
Smart Turn, conditional or strict verification, and independent filter settings.
The preset identifies the starting point. Actual switches are saved per run.
VoxLock is optional and requires verification. It waits for the existing
corroborated reference and can fall back to raw audio. Watch the isolation
status. A warm model alone does not indicate active extraction.

E observes the raw turn in parallel using the original asynchronous probe rules.
At closure it records a conditional decision without blocking for late probes.
Unconfirmed words remain held and visible. F can discard unverified text.
Neither path establishes identity from a human label. Similarities are mean
cosines against earlier confirmed anchors on the latest complete probe. ECAPA
uses its original space and WeSpeaker uses its component of the calibrated
joint vector. The production trained decision uses additional evidence.
Missing scores, unresolved overlap and missing references are unknown.
Speech activity and elapsed silence use the last Silero region, subject to
boundary revisions. A has no VAD. Smart Turn shows its latest actual score
and cumulative call count. Packet timing, HTTP round trip, queue depth, active
RTF, process CPU and resident RAM differ from conversation response latency.

The browser is asked to disable automatic gain, noise suppression and echo
cancellation. Inspect actual browser settings in the diagnostics. The filter
registry accepts per-session stateful processors implementing apply(PCM16).
The available filter is a low-frequency control that lost clean outputs during
Phase 4A. No effective neural environmental denoiser was established. Voice
isolation and bot echo cancellation address separate problems. Provider media
routing, barge-in and acoustic echo cancellation remain unverified.

## Fictional prompts

|Scenario|Test|
|---|---|
|Single caller|আজকে ডাক্তার কখন বসবেন?|
|Two alternating|কাল কি সময় আছে? / বিকেলে হবে? / সকালে চাই।|
|Overlap|Say সোমবার সকালে and বিকেলে যাব simultaneously.|
|Three speakers|নাম লেখাব। / আজ নয়। / কাল আসুন।|
|Other voice first|ফোনটা দাও। Then the intended caller says ডাক্তার দেখাতে চাই।|
|Fan|পাখা চালিয়ে বলুন — রিপোর্ট কখন পাব?|
|Quiet|Softly say আমার একটু জ্বর আছে।|
|Brief|হ্যাঁ। না। কাল। ঠিক আছে।|
|Unfinished|আমি ভাবছিলাম যদি আগামী সপ্তাহে … বুধবার বিকেলে সময় পাওয়া যায় …|
|Hesitation|আমার … মানে … তিন দিন ধরে কাশি।|
|Name and date|ডাক্তার সেনের কাছে বারোই জুন সকাল দশটায় নাম লেখাব।|
|Interruption|A helper plays the assistant saying আপনার নাম বলুন … and the caller interrupts একটু দাঁড়ান, আগে সময়টা বলুন।|

## Validation

Run `python -m unittest discover`, `node benchmarks/test_phase01.js` and
`node --check playback/lab.js`. On a memory-constrained computer, stop the
lab before running a second model-heavy process. Synthetic speech and fake-device
browser tests check routing and replay integrity. Physical Bengali listening,
natural endpoints, speed under load and caller discrimination require human trials.
