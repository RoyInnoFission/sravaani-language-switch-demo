# Office microphone repair · 9C

Starting revision 106bcd88f50e9c51e0af05660fcc949ff30ed879. The operator
reported seven separated Bengali answers, five correct readings and no
caller completions, then a return to the second prompt and substantial
video speech. Those are independent observations. 9B kept no persistent
studio packet history. We could not reconstruct the operator's actual
state transition or inspect their words. No tab or audio was retrieved.

## Diagnosis and safeguards

* In 9B the explicit confirmation copies two provisional anchors and one
  3 s waveform to a session-local bank. Neither a failed speaker probe nor
  an overlap sets confirmed to false. Only a fresh Studio has a fresh role.
  9B had no response/session binding in the renderer. The browser also
  automatically stopped after three minutes. A new capture starts a new
  enrollment. These are possible areas to investigate, not a diagnosis of
  the human observation. No in-session UI regression occurred in our
  instrumented reference run.
* Both the lab's I0 and Studio call Protected, Integrated H3 and the same
  persistent Isolation stream. In the lab an operator-designated sample
  can activate before the second anchor. Studio waits for two guided
  replies, explicit confirmation and a between-turn transition. G uses
  the simulated date slot after the first opening, then an open reply.
  The office view omits plotting computations. It preserves the same
  SraVaani, Silero, Smart Turn, G, VoxLock and dual speaker model paths.
* The repair makes the enrollment arrays read-only, pins both anchors,
  sample, pipe, activation offset and stream instance, and checks the
  newly routed PCM against extraction before G and ASR consume it.
  A lost lock ends the session. There is no raw fallback, background
  reenrollment or identity update. A confirmed session waiting for a
  safe activation boundary has no live caller captions. Before activation,
  setup text is unassigned. A first card can have raw setup silence
  followed by extraction. Every scored speech probe must start after
  activation for caller display.
* The browser checks response owner, sequence, action, output clock,
  confirmation and immutable activation before rendering. Losing sync,
  interruption, a capture gap, stream loss or server error stops capture.
  Never silently return to the second question. Stop, leaving the page,
  the three-minute capture limit and 180 s of server inactivity terminate
  the session. The operator must start a new take to designate a new voice.
* Trained presence, overlap and the display decision remain separate.
  Presence did fire on the wrong speaker. Purity remains unknown even on
  completed matches. No scores authorize anything. The auxiliary raw
  comparison to the anchors' own similarity pooled each encoder's
  score only in the intermediate trial described below. The final
  display checks each window separately. For both encoders, the mean
  similarity to the two enrollment anchors must be nearer to their
  mutual agreement than to the existing 0.20 minimum, on both raw and
  aligned extracted audio. This replaces the additional 9B requirement
  to meet or exceed the anchors' mutual agreement on raw audio. The
  trained verifier, fixed floors, overlap checks and extracted
  consistency checks still apply. No evidence accumulates across
  replies. This heuristic for likely presence is uncalibrated. Correlated
  errors, similar voices and weak references can still admit impostors.
* The old renderer printed every draft before any attribution. The
  new path checks the current prefix on raw and extracted speech before
  returning provisional text. No unscored suffix is appended. It checks
  at most every 1.25 s, ceases retrying after a failed second or later
  check, and defers spans beyond five seconds to the full decision.
  This delays or omits live previews. A turn event remains visible on
  abstention, with expandable unattributed text. Empty events stay
  visible. Copy includes caller matches with their uncertainty labels.
  Keeping words off the caller display does not repair the audio.

## Local operation

In the prior offline development environment run `python run_studio.py`.
Use a fresh [Office tab](http://127.0.0.1:18255/). Stop any old capture first.
Answer two separate fictional prompts alone. Include at least four
continuous seconds in the first answer. Confirm only your own solo
replies. Pause until Enrolled before testing. Use a consenting second
speaker. Check solo, nearby speech alone, overlap, a three-second pause
with continuing background, resumption, a brief answer and a correction.

Before starting another office recording, open the [engineering lab](http://127.0.0.1:18254/#microphone)
and expand Live diagnostics, then Last office session and Refresh local
trace. Check stage, activation, number of starts and paths against the
16 kHz sample ranges. The server keeps a bounded in-memory trace with
no words, embeddings, audio or patient identifiers until another
office start or process exit. The panel shows transitions, endpoints
and the latest packet. It is a server trace, not a recording of the DOM.

## Reproduction

Use the existing local Windows speech fixtures from benchmarks/fictional.ps1,
including four additional fictional phrases, with Playwright on PYTHONPATH
and local Edge. Stop model services before benchmarking to conserve memory.
Run `python -m benchmarks.studio_browser`. Its private test server uses port
18257. An isolated browser uses Chromium's synthetic WAV microphone with
actual getUserMedia, worklet resampling, packet queue, HTTP server and
model inference. No scripted transcripts enter the UI. The harness
clicks the confirmation control for the designated solo replies only.
It checks object continuity and routed bytes, counts draft lengths and
records decisions in the ignored fixture directory. Keep traces local.
Run `python -m unittest discover`, `node benchmarks/test_phase01.js`
and `node benchmarks/test_studio.js` for regression checks.

## Trial design and rejected options

The fixture combines two guided enrollment answers, seven separate
clean answers (including a one-word answer and a correction), a second
voice alone, simultaneous speech, a target stopping while the second
voice continues, a short resumption during ongoing speech and a final
brief answer. It uses two offline English TTS voices, four-second test
gaps and an eight-second gap after setup. The single resumption window
has a 1.5 s internal gap. The primary voice and the competing voice
are synthetic. Sources are reused. The 126.6 s content is the same
across launches. The browser's input clock, lead-in and confirmation
timing vary. These are scenario comparisons, not bit-identical PCM
trials or independent speaker generalization results. The harness
also evaluates the original relative-score condition on the exact
same probes as the final run.

The 9B browser returned 7/7 separated clean answers, four caller matches
and three abstentions. During the other-only interval its live draft
reached 30 words even with a single continuous VoxLock stream.
The wrong voice passed the trained raw coverage test but failed the
last relative check. The draft path had bypassed that decision entirely.
There were no raw decoder ranges after sample 271360. The signal
still supported competing text, so hiding an unverified caption cannot
be counted as improved extraction.

The first intermediate trial pooled relative agreement across each
reply. It completed 6/7 clean replies before exceeding the test's
75 s stop-drain timeout. An additional run omitting office plots
and bounding repeated live checks completed in 204.58 s, including
77.98 s to drain. It withheld all seven clean replies. The anchors'
mutual agreement had risen markedly. The extra comparison wrongly
required a subsequent sentence to be as similar as two particularly
similar enrollment examples. That requirement is not a calibrated
identity test. Pooling was rejected. No timing difference across runs
is attributed solely to the rule change.

## Final Edge results

| Measurement | 9B | 9C |
|---|---:|---:|
| Separated clean replies | 7/7 | 7/7 |
| Clean reply cards given caller label | 4/7 | 6/7 |
| Other-only words in longest live draft | 30 | 0 |
| Other-only decoded words in held review | 30 | 30 |
| Other-only cards marked caller | 0/1 | 0/1 |
| Simultaneous, stop-first and resumed windows given caller label | 0/3 | 0/3 |
| Longest live draft in those three cases, words | 10/30/30 | 0/0/0 |
| Held decoded words in the same windows | 10/30/30 | 11/30/29 |
| Correctly split the resumption | No | No |
| Brief replies matched, before and after competition | 0/2 | 0/2 |
| Approximate stop-first delay, seconds | 9.30 | 9.44 |
| Approximate delay after resumed reply, seconds | 6.25 | 6.62 |
| Activation changes after isolation began | 0 | 0 |
| Decoder ranges marked raw after activation | 0 | 0 |

Delays are relative to nominal source ends on the synthetic input clock,
including fixture padding and any microphone offset. These are not human
speech boundaries. Decisions occurred at samples 1673728 and 1909760
on 9C. No claim about a small delay difference is supported. Real-time
capture lasted 126.59 s and the final browser run returned at 146.78 s,
including 20.19 s after stop. The new checks add work. No latency
improvement is claimed.

In 9C the raw setup interval was [0,281600), followed by VoxLock on
[281600,2025130). The enrollment objects and single stream stayed
fixed through all 683 active feed responses, including the flush.
The DOM remained Enrolled until session end. Five of the six matches
would have failed the old raw relative condition on the identical
probes. This diagnostic does not measure accuracy. The two very short
answers had recognized words that stayed unattributed. The three
overlap cases were held as conflicts. No speaker-pure recovery of
simultaneous speech has been demonstrated. Preview suppression is
a display safeguard. Endpoint tracking still followed competing
activity. Accuracy, the reported reset and safe generalization to
unseen Bengali speakers require independent retesting. No promotion.

426 Python tests passed. Node worklet tests, script syntax checks
and frontend session, sequence, route and regression checks passed.
