# SraVaani ASR workflow

![Current workflow in simple English](Workflow.png)

Read the [simple explanation of every box](Simple%20guide.md) and the [accuracy and test report](../ACCURACY-2026-12-18.md). The diagram shows the available paths. Optional paths are not all enabled together. NeMo's extra word check is off with the default empty word list.

[Open the interactive diagram](Workflow.html) · [Overview SVG](workflow.svg) · [NeMo SVG](nemo.svg) · [Source inventory](file-inventory.json)

GitHub previews the PNG above. Download the diagram folder to use the interactive HTML locally. The source inventory below is a dated review snapshot, not a current count or fingerprint of every file after later publication changes.

This snapshot describes the local code on 18 December 2026. The inventory reads and indexes 281 first-party files, including 269 Python files and 40,206 source lines. It includes the ASR repository, its tests and tools, gateway source and tests, workspace preparation scripts and the current website launcher. Runtime-critical functions were inspected separately. Third-party environments, generated histories, recordings, training corpora and binary model content are outside the source review. File hashes, definitions, imports and line numbers are recorded in the inventory.

## Main workflow

```mermaid
flowchart TD
  Browser["Browser microphone<br/>mic.js and mic-worklet.js"] --> Capture["Requested browser echo cancellation and noise suppression<br/>Resample to 16 kHz mono PCM16"]
  Capture --> Web["HTTP start / audio / finish<br/>live_server.Engine"]
  Phone["Configured call gateway<br/>VoiceSession and TurnStreamClient"] --> Worker["voicebot_worker /stream<br/>call UUID, sequence, playback state"]
  Worker --> Track["Mono input or explicitly selected caller track"]
  Web --> Orchestrator["TurnStream.feed"]
  Track --> Orchestrator
  Orchestrator --> Raw["Original audio"]
  Raw --> VAD["Silero speech activity"]
  Raw --> Silence["Amplitude silence timeline"]
  Raw --> Voice["Speaker evidence<br/>ECAPA and pyannote"]
  Raw --> Isolation["Optional VoxLock extraction<br/>after confirmed voice reference"]
  Raw --> ASR["ASR waveform"]
  Isolation -. "When enabled and ready" .-> ASR
  VAD --> Windows["Bounded overlapping speech windows"]
  ASR --> Windows
  Windows --> Mel["128-band log-Mel and normalization"]
  Mel --> Encoder["SraVaani ONNX acoustic encoder<br/>prepared INT8 graph when compatible"]
  Encoder --> CTC["ONNX CTC head"]
  Encoder --> LID["Linear language probe and smoothed language path"]
  CTC --> Candidates["Multilingual and language-conditioned candidates"]
  LID --> Candidates
  CTC -.-> NeMo["Optional NeMo CTC word spotting<br/>inactive with current empty glossary"]
  NeMo -. "matched glossary spelling" .-> Candidates
  Candidates --> Draft["Independent live caption decoder<br/>editable preview"]
  Candidates --> EOT["VAD pause + transcript continuation rules<br/>CTC blank tail and token margin"]
  Voice -.-> Gate["Optional strict caller guard"]
  EOT --> Gate
  Gate -->|"Direct microphone or accepted"| Final["Eligible final rereading<br/>Bengali precision, Hindi precision, English Whisper"]
  Gate -->|"Rejected in guard mode"| Held["Held metadata and reason<br/>no accepted transcript"]
  Final --> Text["Final text and raw CTC evidence"]
  Text --> Events["HTTP results and SSE events"]
  Held --> Events
  Text --> Diagnostics["Asynchronous age, quality and name diagnostics"]
  Diagnostics --> Events
  Route["Phone route report<br/>USB Android or explicit worker route input"] --> Events
  Events --> UI["Website<br/>live text, EOT, age, loudspeaker, JSON"]
  Events --> Gateway["Configured gateway<br/>qualification and intent boundary"]
  Gateway --> Agent["Agent, tools and TTS<br/>outside ASR"]
```

<!-- SIMPLE-workflow -->

**What each part does**

1. **A · You speak into the microphone** — This is where your voice enters when you speak into the website. The browser turns the sound into small pieces that the program can read.

2. **B · A caller speaks on the phone** — This is where a caller’s voice enters during a phone call. It sends the caller’s sound to the speech program.

3. **Receive sound from the website** — This receives sound from the website and keeps track of your recording. It sends each piece of sound to the next step.

4. **Receive sound from the phone call** — This does the same job for phone calls. If the caller and the bot have separate audio tracks, it can select the caller’s track.

5. **Keep listening and organize the reply** — This keeps the steps working together while sound arrives. It tracks the current reply and collects the words and checks needed to finish it.

6. **Record quiet moments** — This records when the sound becomes very quiet and how long the quiet lasts. A quiet moment by itself does not mean that you have finished speaking.

7. **Find speech and work out the words** — Silero checks which parts sound like speech. SraVaani then listens to the sound and works out the likely letters and words.

8. **Extra word check · NeMo** — This can help the program recognize words from a special list, such as doctor names. The default list is empty, so this step is currently off.

9. **Choose the language and write the words** — This works out whether you are speaking English, Hindi or Bengali and chooses a possible transcript. On the test website, it also makes the writing follow the detected language.

10. **Show words as you speak** — This shows words while you are still speaking. The words can change as the program hears more of your sentence.

11. **Have you finished speaking?** — This tries to decide whether you have finished your reply or are just taking a breath. It looks at the pause and the words you have spoken.

12. **Check whose voice it is** — This compares voices and checks whether people may be speaking at the same time. In Direct microphone mode it only shows checks. In filtering mode it can help block a reply.

13. **Let the reply through or block it** — This decides whether a finished reply can continue. When voice filtering is on, a reply can be held if the voice check does not pass.

14. **Explain a blocked reply** — This shows why a reply was blocked. That reply is not added to the accepted transcript.

15. **Check the finished words once more** — This prepares the finished text for the reply. When suitable, another speech model checks the wording before the text is shown.

16. **Add extra details** — This adds extra information, such as an estimated age, sound quality and possible names. These checks can finish after the words appear. Loudspeaker status needs a report from the phone.

17. **Show the results on the website** — This shows your words, finished replies, turn endings and extra information on the page. You can also download the recorded results.

18. **Let the connected phone bot answer** — For a connected phone bot, accepted words can go to the assistant. The assistant decides what to do and prepares a spoken answer. The normal microphone test page does not automatically send replies to the booking assistant.

<!-- END-SIMPLE-workflow -->



The diagram's raw-to-ASR route and extraction route are alternatives controlled by configuration. VAD and speaker comparisons continue using aligned original audio when extraction is enabled. Guard mode can perform ASR decoding before the final decision withholds speech. It cannot be described as preventing all background audio from reaching ASR.

## Browser path

1. [mic.js](../../playback/mic.js) requests one microphone channel with echo cancellation and noise suppression. These are browser requests whose actual behavior depends on the device. Automatic gain control is requested off.
2. [mic-worklet.js](../../playback/mic-worklet.js) downsamples to 16 kHz signed PCM16, emitting 20 ms blocks. The output connected to the speakers is silent. The browser generally batches requests around 160 ms and shortens batches near a predicted endpoint.
3. [live_server.py](../../playback/live_server.py) validates the local host, stream owner and packet sequence. Automatic language mode constructs TurnStream. A fixed-language request uses MicrophoneStream.
4. The current [website launcher](../../run_live_test.py) enables script matching, Hindi precision, English Whisper final rereading and the trained telephone profile. Its default UI mode is Direct microphone. That mode creates diagnostic VoiceSession observations rather than a rejecting SpeakerGuard.
5. Direct microphone allows final transcripts and age jobs without enrollment. Filter other voices creates a guard. Caller-only isolation adds the VoxLock trial. Turning language tracking off disables the associated voice mode in this UI.
6. Captions and turn results arrive in HTTP responses. SSE carries transcription and asr_metadata. The microphone activity indicator is based on local sound level and can respond to background noise. The displayed EOT comes from the backend endpoint metadata.

The website's Conversation preview is an optional mode. It sends accepted turns to the local conversation service. When an answer needs the model, the service sends the words and reply instruction to port 17866. See [what the model received for a Bengali–English sentence](../json-examples/README.md). Direct microphone mode displays the transcript without starting a conversation.

## Core recognition and language path

[sravaani.py](../../sravaani.py) owns SentencePiece, the ONNX acoustic encoder and the separate ONNX CTC head. The prepared streaming INT8 graph is selected only when its saved identity matches the original encoder and both graph files exist. The local check selected stream-int8/encoder.onnx with CPUExecutionProvider.

[live_decoder.py](../../playback/live_decoder.py) uses the same acoustic output for language evidence and token paths. A 2,048-element feature formed from central and full-window encoder averages feeds the frozen linear probe in assets/probe-hi-bn-en.npz. decode_path smooths language transitions. This avoids a separate language model inference pass for every crop.

The recognition crop width is 1.28 seconds and the live cell hop is 480 ms. Crop results are cached only for identical input bytes. Full-span emissions and refined readings have their own bounded caches. The implementation provides incremental windows over an utterance model.

[turn_routing.py](../../playback/turn_routing.py) combines language spans, multilingual readings, conditioned alternatives and context matches. The current website enables SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE. With that flag, an eligible language-conditioned reading follows English Latin letters, Hindi Devanagari or Bengali script. English loanwords stay in the surrounding script. The original unmasked CTC evidence is kept separately.

[live_caption.py](../../playback/live_caption.py) makes an independent provisional reading. It resets accumulated tokens when the detected language changes. Caption agreement is revisable and does not authorize an intent. A strict guard can suppress previews as well as finals.

Final rereading is conditional, not mandatory on every turn. Bengali uses a full-precision SraVaani pass, lexical/context weights and consensus safeguards. Hindi can use a precision pass. English can use the local multilingual Whisper Base model. Structured fields, short spans, language changes and polarity checks can preserve the earlier reading. There is no generally deployed translation stage.

## Endpointing and interruption flow

```mermaid
flowchart LR
  Audio["Speech regions"] --> Gap["Possible pause"]
  Gap --> Draft["Reuse / update transcript candidate"]
  Draft --> Rules["Incomplete phrase, filler,<br/>structured field and pause history"]
  CTC["Cached CTC tail<br/>blank frames and token margin"] --> Rules
  Rules --> Wait["Wait for the selected pause"]
  Pace["Speaking pace and earlier pauses"] --> Rules
  Smart["Optional Smart Turn audio score"] --> Rules
  Wait -->|"Speech resumes"| Audio
  Wait -->|"Enough silence or explicit stop"| Close["Finalize turn"]
  Close --> Guard["Apply guard if selected"]
  Guard -->|"Accepted"| Emit["Return final transcript"]
  Guard -->|"Rejected"| Hold["Return held reason"]
  Emit --> Qualify["Gateway playback interruption qualification"]
  Qualify -->|"Allowed"| Cancel["Cancel agent generation / playback"]
  Qualify -->|"Rejected"| Keep["Keep playback"]
```

<!-- SIMPLE-endpoint -->

**What each part does**

1. **Find a possible pause** — The program notices that speech has stopped for a moment.

2. **Check the sentence** — It looks at the words to see whether you may still be in the middle of a thought.

3. **Wait for a continuation** — It gives you time to continue. If you speak again, it keeps listening.

4. **Finish the reply** — When the waiting time has passed, it treats the reply as finished. Voice filtering can still hold the reply if that mode is on.

5. **Decide whether to stop the bot** — During a phone call, the program makes another check before interrupting the bot’s spoken answer.

<!-- END-SIMPLE-endpoint -->



[turn_endpoint.py](../../playback/turn_endpoint.py) starts with a one-second wait for ordinary replies. [Speaking pace and wording](../../playback/speaking_pace.py) and the optional [Smart Turn audio model](../../playback/smart_turn.py) help decide whether to wait longer. A clear Bengali ending can close after 640 ms. If sound rises just before the cutoff, the system can listen for up to 128 ms more to check whether the speaker has restarted. A request for thinking time can keep the turn open for up to four seconds.

For eligible Bengali speech in Direct microphone mode, the system can start checking the final wording during the pause. If speech resumes, it discards that provisional result. The final transcript is released after the turn closes. See the [measured pause and delivery results](../BENGALI-PAUSES.md).

An optional pyannote speaker-change experiment adds bounded look-ahead around some gaps. It is separate from the normal pause rules and requires SRAVAANI_SPEAKER_CHANGES=on.

The gateway's [session.py](https://github.com/Subhajit53/voicebot-AI-agent/blob/codex/local-progress-2026-12-18/src/voice_agent/session.py) retains separate capture and recognition tasks. [interruptions.py](https://github.com/Subhajit53/voicebot-AI-agent/blob/codex/local-progress-2026-12-18/src/voice_agent/interruptions.py) checks speech duration and recognized content. In the guarded gateway route, an accepted worker speaker decision is also needed. Raw VAD activity alone does not cancel the agent. This logic still has known false rejection and interruption limitations.

## Speaker evidence and optional isolation

```mermaid
flowchart TD
  Raw["Original waveform"] --> Seg["Pyannote segmentation<br/>solo activity and overlapping pairs"]
  Seg --> Clean["Choose a usable dominant solo segment if available"]
  Clean --> ECAPA["ECAPA embedding"]
  Clean --> WeSpeaker["Optional WeSpeaker embedding"]
  ECAPA --> Identity["Call-scoped provisional and confirmed opening references"]
  WeSpeaker --> Fusion["Optional telephone fusion / trained verifier"]
  Fusion --> Identity
  Identity --> Mode{"Selected mode"}
  Mode -->|"Direct microphone"| Observe["Diagnostic VoiceSession<br/>does not reject text"]
  Mode -->|"Guard"| Strict["CallerIdentity + corroboration<br/>overlap and playback checks"]
  Strict --> Accept["Accept or hold turn"]
  Identity -. "Confirmed source samples" .-> Vox["Optional VoxLock reference"]
  Vox -.-> Extract["Extract ASR waveform<br/>report active / learning / unavailable"]
```

<!-- SIMPLE-speaker -->

**What each part does**

1. **Check who is speaking** — The program looks for one voice or several voices in the sound.

2. **Learn a reference voice** — When filtering is on, it uses suitable opening replies to learn the caller’s voice. Later replies are compared with that voice.

3. **Choose how to use the check** — Direct microphone mode shows the check without blocking the words. Filtering mode can hold speech that does not pass.

4. **Try to separate the caller’s voice** — The optional isolation feature tries to remove other voices before speech recognition. It needs a learned caller voice and is off by default.

<!-- END-SIMPLE-speaker -->



[speech_check.py](../../playback/speech_check.py) submits short bounded probes on a single background worker. ECAPA estimates voice similarity. Pyannote supplies overlap and solo activity. Their evidence is distinct from the amplitude silence timeline. [voice_fusion.py](../../playback/voice_fusion.py) adds the optional WeSpeaker encoder. [telephone_verifier.py](../../playback/telephone_verifier.py) contains the newer trained enrollment and reply scorer. Neither runs NeMo speaker diarization.

[caller_isolation.py](../../playback/caller_isolation.py) owns VoxLock. It waits for corroborated opening samples and a prepared reference. If unavailable or if extraction fails, it returns original audio and records its state. Selecting the option does not prove extraction activated.

## Metadata

| Visible result | Actual source | Conditions |
|---|---|---|
| Speaking / quiet | Browser capture peak | Sound activity can include noise |
| End of turn | TurnStream endpoint and pause reason | Includes held turns |
| Transcript | SraVaani CTC and eligible final rereading | Accepted finals; captions are provisional |
| Language | Acoustic language spans plus written-word decisions | Script matching enabled on current page |
| Age range | Selected speech → raw ECAPA → VANPY TIMIT ANN | At least 1.5 seconds usable speech; asynchronous, uncalibrated |
| Loudspeaker On / Off | Actual call route report | Browser mic alone leaves Unknown |
| Raw CTC | Unmasked model token path | Separate from corrected text |
| Roman Bangla | Derived from Bengali text through offline pronunciation mapping | Not an independent ASR stream |
| Names / doctors | Text and glossary evidence | Candidate diagnostics |
| Quality / echo | Diagnostic analysis, with playback reference when supplied | Does not establish recognition accuracy |

[asr_events.py](../../playback/asr_events.py) emits schema, stream and turn IDs, timing, speaker decisions and asynchronous metadata revisions. Raw transcripts and metadata can be downloaded together. [senior_voice.py](../../playback/senior_voice.py) schedules bounded diagnostics. Its senior heuristic is separate from the current [age_range.py](../../playback/age_range.py) neural regressor. The age card preserves the most recent valid reading until a new one arrives and resets with a new recording.

## NeMo verification

**The copied NeMo code works. Glossary biasing is inactive in the default configuration.**

| Check | Observed result |
|---|---|
| Full NeMo toolkit import in the local ASR environment | Not available |
| Copied context graph and CTC spotter modules | Import and run |
| Official source comparison | Both match the NeMo 2.5.0 wheel after import relocation |
| Default glossary | Zero effective terms |
| Default WordSpotter object | None |
| Default worker ctc_ws_active value | Would be false for this model configuration |
| Isolated real-audio replay with temporary term आपके | 2 spotter calls, 1 matching call |
| Result metadata | ctc-ws decoder and context_terms containing आपके |
| Deterministic actual-tokenizer control | Passed |
| Empty-glossary control | Passed |
| Full ASR unit suite | 178 passed |

The temporary test selected a word already heard in the same Hindi recording. It exercises the integration and is not an independent accuracy evaluation. No terms were added to the application's glossary and no running microphone session was changed. The real website's health route exposes only its app signature, so the runtime object check was performed in an isolated process with the launcher's default glossary. We did not attach to the live Python process. An inherited custom SRAVAANI_CONTEXT_TERMS setting would need its own check.

The relevant files are [nemo_ctc_ws/__init__.py](../../nemo_ctc_ws/__init__.py), [context_graph_ctc.py](../../nemo_ctc_ws/context_graph_ctc.py) and [ctc_based_word_spotter.py](../../nemo_ctc_ws/ctc_based_word_spotter.py). The loader is in live_decoder.py. TurnStream calls the spotter on stable/completed spans. The core transcribe method also supports it. The spotter consumes frame probabilities produced by SraVaani, builds/searches a glossary graph and merges accepted hits into text. A miss falls back to the ordinary decoder.

The code is a copied CPU-compatible portion of NeMo 2.5.0. There is no full NeMo training process or separate NVIDIA acoustic checkpoint executing in the verified environment. NVIDIA's [word-boosting documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/asr_customization/word_boosting.html) describes decoding customization. Current documentation also contains methods that this repository does not implement. The exact copied implementation is verified against the [2.5.0 package](https://pypi.org/project/nemo-toolkit/2.5.0/).

[Runtime evidence](nemo-runtime.json) · [Source provenance](nemo-provenance.json) · [Unit log](verification.txt) · [Source code](../../test_nemo_ctc_ws.py)

## Gateway, alternatives and offline tools

The ONNX [voicebot_worker.py](../../voicebot_worker.py) provides /stream, /transcribe, /events, /playback-reference and /health. It supports explicitly declared caller_left and caller_right layouts on streams. The gateway's TurnStreamClient currently sends mono and does not select those layouts. Production provider track wiring is a separate integration requirement.

The gateway source also contains [asr_worker.py](https://github.com/Subhajit53/voicebot-AI-agent/blob/codex/local-progress-2026-12-18/src/voice_agent/asr_worker.py), a separate PyTorch utterance worker using a selected-language decoder. It does not expose the same automatic streaming capabilities and has no copied NeMo CTC-WS import. The running service is chosen by deployment configuration. This audit does not verify the live production service or start a real call.

The gateway's app reads worker capabilities. session.py captures and routes calls, turn_stream.py streams audio, phone_recognition.py handles numeric-field fallback, and interruptions.py qualifies barge-in. Agent intent, appointments, booking tools, database access and TTS are downstream of this ASR diagram and are indexed in the file map.

The repository also retains offline routes through demo.py and detector.py, acoustic language-probe preparation, multilingual training/evaluation, Bengali batch review and model-conversion utilities. These files are indexed as tools and tests, not drawn as services executed for every microphone packet. Installing a training dependency or retaining an old experiment does not mean it runs in the active inference path.

The diagram documents implementation and activation. It does not prove the requested EOT or speaker-acceptance targets.
