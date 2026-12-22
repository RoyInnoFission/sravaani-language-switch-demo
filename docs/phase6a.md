# Phase 6A • Bengali conversational endpoints

Branch parent 88356d73793f49f8c5c4117db3612a3d2863ee02. This is a separate
local experiment. The original launcher, Phase 5B lab, production turn
router, speaker guard, extraction and noise code remain available.
The endpoint launcher never loads speaker models, uses no isolation or
noise filter and disables English Whisper verification and rereads.
Multilingual SraVaani, its existing precision rereads and language
detection stay enabled. Smart Turn uses its packaged feature extractor.
It does not require a Whisper transcript. No assistant action is possible.

## Launch

From the phase01 worktree on the development computer, use PowerShell.

~~~powershell
$env:PYTHONPATH = (Resolve-Path '..\language-change-detector\.venv\Lib\site-packages').Path
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
python run_live_test.py --endpoint --port 18254 --open
~~~

Open http://127.0.0.1:18254/#microphone in a fresh tab. Leave previous
pages open to preserve their in-memory recordings. Each tab owns its own
take. An old page cannot supply a take to the new one. Use Ctrl+C to
stop a foreground server. Use --lab instead of --endpoint for Phase 5B
after stopping this server.

## Architecture

~~~mermaid
flowchart TD
    M[Mic or consented replay] --> P[16 kHz mono PCM on sample clock]
    P --> V[Silero V6 speech regions]
    P --> S[SraVaani streaming ASR and language cues]
    V --> G[Pause candidate]
    G --> T[Smart Turn 3.2 on up to eight seconds]
    G --> B[B fixed 600 ms]
    T --> A[A legacy adaptive]
    T --> C[C probability threshold]
    T --> D[D acoustic confidence and pace]
    D --> E[E expected reply type]
    E --> F[F Bengali draft cues]
    S --> A
    S --> F
    A & B & C & D & E & F --> W[Selected wait and resumption checks]
    W -->|Speech resumes| G
    W -->|Endpoint| R[Final SraVaani reading]
    R --> L[Local cards and timeline]
    H[Human marks on saved take] --> L
~~~

## Source audit

* playback/mic-worklet.js converts the device clock to 16 kHz mono PCM16
  with 20 ms capture blocks. The page verifies sample offsets and sends
  160 ms packets plus a partial tail and finish. Phase 6A has no alternate
  waveform route. Browser, worker and decoder times never move a sample.
* playback/turn_routing.py normalizes VAD-only RMS toward .03 with gain
  capped at 20. Silero uses 512 samples (32 ms). A firm onset needs .38,
  with duration strictly greater than two frames. Five frames below .16
  confirm offset at the **first** low frame. A strong .65 edge can protect
  a short resumption. With no firm regions, a connected weak band needs
  five frames at .065 or above, a .19 peak, three at .125 and at least
  seven frames of span. Tentative-only endings need corroborating CTC
  evidence. An endpoint may therefore have no text.
* The existing adaptive path prepares a draft with 125 ms right context.
  It consults text, CTC blanks/margin, short final bursts, held sounds,
  repeated internal pauses and pace. Smart Turn normally runs once per
  new eligible region tuple when the proposed wait is at least 1000 ms,
  no structured field is active, there are at least five voiced frames,
  nonempty draft rows and a firm last region. A forced close does not
  initiate a new check. A changed VAD boundary can trigger another check.
* playback/smart_turn.py uses the pinned v3.2 CPU ONNX model with two
  intra-op threads. Input starts up to 125 ms before first onset and ends
  125 ms after the latest offset, clipped to the last eight seconds.
  Short history is left-zero-padded before normalization. A value nearer
  one supports completion. Missing output is unknown. A high score does
  not settle a transcript continuation in the legacy policy.
* playback/turn_endpoint.py and speaking_pace.py use 1000 ms for many
  ordinary pauses. Explicit confirmations can start at 550 ms and reach
  200 ms with confirmation context. Other context targets are FAQ 450,
  doctor 800 and symptoms 1000 ms. Bengali quick endings use 640 ms,
  other likely completions 720 ms and questions can use 800 ms before
  context. Relevant acoustic cutoffs include .60 for uncertainty, .90 for
  likely completion and .12 for strong incompleteness. A short explicit
  confirmation need not invoke Smart Turn. Unfinished words, connectors,
  thinking or a held sound can wait 1750–3400 ms plus pace adjustments,
  capped at 4000 ms. The normal context range is 200–4000 ms.
* A possible rising onset near the deadline can add four VAD frames
  (128 ms). Resumption protection, including the 80 ms boundary allowance
  on long waits, can keep adjacent bursts together. A continuation arriving
  before the chosen deadline can bridge the whole gap. A 30 s internal
  capacity rollover carries a pending turn and its legacy hold policy.
  Stopping the mic forces a flush and is not an automatic success.
* A slow CPU can delay receipt of a decision without changing its nominal
  endpoint. Precision rereads may run speculatively during silence and
  outstanding work may block the final card. Script disagreement may
  change a draft or language route. Without aligned words the earlier
  74.26 s human take cannot establish fragmentation or a script-related
  endpoint error. Its reported delivery times are not silence thresholds.

## Experimental policies

All use the same VAD and SraVaani path. B disables Smart Turn. C–F score
firm candidates even when the legacy wait or draft would have skipped a
check, retaining the five-frame evidence floor. No extra score is taken
when a cached one exists. The inherited VAD release and rising-onset
protection give hysteresis. There is no repeated polling of one pause.

| Arm | Rule and rationale |
|---|---|
| A | Original 5B core endpoint with supplied legacy context. General and question map to FAQ, date and phone to doctor, description to symptoms. |
| B | Existing 600 ms fixed Silero control, long enough to exceed ordinary VAD hangover. No semantic decision. |
| C | Smart Turn alone at a valid candidate. At least .50 gets 500 ms, the midpoint of the question range. Lower/missing gets 2000 ms so uncertainty cannot stall forever. |
| D | Separate strong (.80), ambiguous (.40–.80 exclusive of .80) and low confidence. Wait 500, 900 or 1600 ms respectively. Add up to 400 ms to non-firm waits for pace below 120 words/min or prior gaps above 400 ms. |
| E | D plus reply context. Non-low confirmations 320/400 ms, questions 500 or 600 ms plus ambiguity allowance, entities 800/900 ms plus pace up to 1000. Descriptions get at least 1000 ms plus pace. Low evidence keeps D's longer wait. |
| F | E plus lightweight NFC-normalized draft endings. An open connector, title, unfinished time or short digit string in phone context gets at least 1800 ms plus pace. With score at least .40 an acknowledgment can use 320/500 ms, a requested short name/date 800–1000 ms and a closing predicate 550 ms. |

The 320 ms floor spans two packets. A .40–.80 grey band avoids assigning
all weak scores the same meaning. Ten digits is a heuristic for a local
number, never a validation or authorization rule. Number words can escape
this cue. F cannot turn weak audio into a fast positive. C–F ordinary
candidate waits are bounded to 2400 ms before the inherited one-time
onset extension. Rollover can retain the original up-to-four-second hold.
These choices are hypotheses, not learned Bengali calibration.

## Guided human review

1. Use consenting speakers, fictional information and one prompt per take.
   The 12 prompts cover brief answers, unfinished requests, three questions,
   correction, a name, date/time, fictional digits, a longer slow explanation,
   separate replies, regional code mixing and two additional open clauses.
   Select the intended preceding question in Expected reply.
2. Opt into memory retention. Record once. Allow about five seconds after
   the last phrase before Stop so a forced finish is distinguishable.
3. Listen from the cursor, scrub the timeline and mark every intended
   speech end at the end of the final word. Do not mark the end of a
   hesitation. Live marks include human reaction time. For a blinded
   evaluation collect independent marks before examining model output.
4. Keep the same expected reply and replay A–F. Human marks follow the
   take and never enter the policy. The nearest-mark difference is a
   visual aid, not a one-to-one assignment. Review each card separately.
   Save ratings after editing marks and before replay. Only saved ratings
   persist in ignored .local-demo/phase6a/observations.jsonl. Forget the
   take to remove it from browser review.
5. Check the actual words and ownership of a date, name or number by
   listening. Script switching alone is not a boundary error. Use local
   speakers without imposing a Kolkata pronunciation or inferring age.

[Measured replay and limitations](phase6a-results.md)
