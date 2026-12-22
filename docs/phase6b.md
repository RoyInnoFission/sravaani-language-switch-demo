# Phase 6B · Hybrid Bengali conversational endpoints

G is opt-in in the local endpoint lab, based on Phase 6A commit
daab1f2dee848aa3279e4b2547d91eca007055be. See [development results](phase6b-results.md).
The regular application, speaker authorization and deployed defaults are unchanged.
The lab has no assistant actions. It uses the same multilingual SraVaani decoder,
Silero v6 and Smart Turn 3.2 as Phase 6A, with speaker processing, extraction,
noise filtering and English verification off. No model or weight changes.

## Start locally

If the endpoint server is already running, open a **fresh tab** at
[the microphone lab](http://127.0.0.1:18254/#microphone). Look for Phase 6B.
Keep an older tab open if it holds a recording. A take lives in its own page
and cannot be recovered from ratings. Run only one active microphone session.

For a cold start, use PowerShell from the parent of the phase01 worktree
on the development machine with its existing offline dependencies.

~~~powershell
Set-Location .\phase01
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --endpoint --port 18254 --open
~~~

Wait for Ready. Stop a foreground server with Ctrl+C. To reproduce the original
lab use the pinned Phase 6A commit in a separate worktree. Selecting A through F
in this lab retains their decisions with added diagnostics.

## Independent microphone pass

1. Select a guided prompt and check **Expected reply** against the *preceding*
   question. Prompt letters describe scenarios. The separate configuration
   selector starts on A. Choose G for the new policy.
2. Enable in-memory retention for replay. Use fictional details. Speak naturally
   and leave at least 4.5 s after the final phrase before stopping. Mark each
   intended handover at the end of speech, before trailing silence. Play from
   the cursor and correct marks before rating.
3. Replay the same take in A, C, D, E and G without changing expected reply.
   Rotate the first configuration across takes. For a separate context check,
   compare Open reply with Doctor name or Date or time on the same recording.
   No guide words, marker positions, expected counts or ratings enter the policy.
4. Rate and save each card **before** the next replay. Count a merged group or
   fragmented request once on its first affected card. Mark early cuts even
   when empty. Use Recognition error for wrong words at the right boundary,
   and Processing or queue delay for a late display with a good audio cut.
   Both can coexist with Correct endpoint. Mark a preserved correction only
   after hearing the original and replacement in one turn.
5. Expected counts come from marks. Detected counts include all automatic
   endpoints. Manual stops are separate. The three error counts reflect the
   latest saved tags per card in that run. A dash means no rating or mark yet.
   Nearest-mark deltas may share a detection and are visual aids only.
   The local log appends each rating, including any private text, under
   .local-demo/phase6b/observations.jsonl. Keep this directory private.
   Forget clears the browser take. It does not delete saved ratings.

Prioritize short independent answers, a pause after a temporal expression,
three separate questions, a corrected date, time or doctor, fictional grouped
digits and a slow explanation with two related symptoms. Compare roughly
0.65, 0.85, 1.15 and 1.45 s before a correction, then try a genuine handover
with a new request. Repeat with code switching and an ordinary local accent.
One uninterrupted natural take per comparison is more useful than recreating
an old recording from a draft.

## How G chooses silence

The existing router supplies speech regions, candidate drafts, pace, prior
gaps, held-sound evidence through adaptive cues and cached acoustic completion.
The experimental lab scores eligible pauses once per region key. A firm
candidate has a non-tentative last region and Smart Turn score at least 0.50.
The input for the stability test is the same normalized draft and VAD key at
least 160 ms apart on the audio clock. A cached draft can satisfy this test.
It does not provide independent confirmation of the words.

Ordered arbitration gives incomplete numbers and explicit trailing repairs,
connectors or repetition priority. Next come entity handling, weak or empty
evidence, confirmation, question, description and open-reply rules. The
following targets are development assumptions in milliseconds.

| Context | Starting target and rationale |
| --- | --- |
| Yes or no | A stable acknowledgment with at least 160 ms of voice and a firm VAD region gets 500 for strong completion or 640 for weak completion. A low-scoring changing draft waits at least 1600. Strong acoustics can independently close a confirmation at 500. |
| Question | 500 for firm completion, otherwise 2000 on an ordinary draft. This can still split a confidently unfinished question. |
| Doctor or date/time | 1000–1200 for a plausible answer, 1800–2200 for a pending title, weak region or empty draft. Trailing repair markers get 2100–2500. |
| Telephone | Count decimal characters and individual digit words across scripts. Counts other than ten get 2400–2800. Ten gets ordinary entity grace. This assumes a domestic number and cannot validate prefixes, restarts or grouped number words. |
| Detailed description | Use the adaptive wait capped at 3200, a floor of 1800–2200 for probable continuation or 1400 for a stable closing predicate with strong evidence, and prior longest gap plus 300 capped at 2800. Take the largest. |
| Open reply | Explicit open tails and temporal expressions get 2100–2500. Held sounds or credible adaptive continuations get at least 1800. Firm ordinary endings get 700–1100. Uncertain evidence generally gets at least 1600. |

The pace increment takes the greater of 5 ms per word/minute below 120
and the amount by which the longest internal pause exceeds 500 ms, clipped
to 0–400 ms. Entity grace uses at most 200 ms of this. G caps its own choice
at 3600 ms. The inherited rising-onset check may extend a cut by four VAD
frames, up to 4000 ms, and resumed speech cancels a pending boundary.
The current draft and adaptive policy can change as new speech arrives.

Unicode NFC, case folding, joiner removal and punctuation splitting precede
short lexical checks. The same negative can be a complete confirmation or
a repair cue in a slot. A matching prefix on a later multiword G turn flags
the previous nonempty card in that session for reconfirmation. This weak
hint can be wrong. Both cards remain intact and neither is acted upon.
No rule can anticipate a repair after the wait expires.

## Reading the evidence

The timeline shows Silero regions, Smart Turn inputs, automatic cuts and
human marks. Expand Candidate decisions and scores for candidate changes.
Cards show the arm, expected context, applicable draft flags, VAD edges,
score, rate, internal gaps, entity state, selected wait and other timing
options. Control comparisons are informational. Only G arbitrates the
hybrid options. A dash indicates missing evidence, including Smart Turn
in B. Manual stops may have no eligible pause.

Use audio-clock silence and the cut time for endpoint review. Packet alignment,
decision work, decoder finalization, estimated queue time and wall time to
text describe different intervals. An empty card has no text latency.
A no_transcript event means no final selection. A weak_evidence event can
occur for an all-tentative onset with fewer than two raw tokens and missing
or weak CTC tail evidence. Inspect the original audio for missed speech.
Neither outcome proves the audio was silent.
