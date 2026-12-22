# SraVaani — complete ASR and microphone workflow

The source-timed adaptive/classic microphone and its adaptive PCM worker are
the official integration baseline on main. They share the multilingual recognition
core. The Phase 9G guided-enrollment demo remains a separate research track
for persistent extraction and Hybrid G.

| Architecture | Git revision | Launcher |
| --- | --- | --- |
| Official adaptive/classic microphone, source-timed replies and alternate-speaker tracking | [main](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/main) | `python run_live_test.py --classic-mic --port 18284` |
| Official adaptive gateway integration baseline | [main](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/main) | `SRAVAANI_ADAPTIVE_CALLER=on`, then `python voicebot_worker.py --port 8104` |
| Phase 1–6A diagnostic and endpoint laboratory, including A–F comparisons | Main | `python run_live_test.py --endpoint --port 18254` |
| Experimental professional Phase 9G demo and engineering laboratory | [36be717](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/36be7171abf89bca8e1c72aef31218f910d97768) | `python run_studio.py` |

## Official integration workflow

```mermaid
flowchart TD
    Mic["Browser AudioWorklet"] --> PCM["16 kHz PCM and sequence clock"]
    Phone["Gateway / stream API"] --> PCM
    PCM --> Speech["Silero VAD and adaptive caller gate"]
    PCM --> Speaker["ECAPA, WeSpeaker and Pyannote evidence"]
    Speaker --> Tracks["Caller and alternate-speaker evidence"]
    Tracks --> Speech
    Tracks --> Rescue["Conditional Sortformer / SepFormer / VoxLock support"]
    Rescue --> Speech
    Speech --> Recognition["SraVaani ONNX encoder and CTC decoder"]
    Recognition --> Language["Language probe and multilingual candidates"]
    Recognition --> Terms["Optional NeMo CTC word spotting"]
    Language --> Endpoint["Smart Turn and adaptive pace / pause rules"]
    Terms --> Endpoint
    Endpoint --> Final["Sample-aligned final decision"]
    Speaker --> Final
    PCM --> Draft["Browser-only source-timed provisional caption"]
    Draft --> Review["Local microphone transcript and review"]
    Final --> Review
    Final --> Worker["Accepted final result in adaptive worker"]
    Worker --> Gateway["Voicebot gateway and downstream authorization"]
```

The worker has its own telephone speaker profile and streaming contract.
The browser-only provisional caption and review surface are available in the
classic microphone interface. The components shown as conditional require
compatible models and eligible evidence. The baseline is available for
integration and supervised testing while production acceptance remains pending.

The merged Phase 1 transport ledger detects missing/duplicate samples without
exporting recordings. The microphone worklet now acknowledges the final drain.
The optional Phase 4B–6A laboratory has sample-aligned speech, decoder and
endpoint diagnostics. The measured evidence and decisions about which
experimental paths to promote are recorded in
[official integration](official-integration.md). Hybrid G and dependent
Phase 7–9 experiments remain on their original research branches.

## Complete research inventory

```mermaid
flowchart TD
    Mic["Browser microphone"] --> Capture["PCM capture and 16 kHz resampling"]
    Phone["Telephone gateway / PCM worker"] --> Capture
    Capture --> Mode{"Selected architecture"}
    Mode --> Office["Phase 9G professional demo"]
    Mode --> Classic["Adaptive/classic microphone"]
    Office --> Guided["Two guided replies and explicit operator confirmation"]
    Guided --> Reference["Fixed caller reference"]
    Reference --> Vox["Persistent VoxLock extraction"]
    Classic --> Tracks["Adaptive caller evidence and alternate voice tracking"]
    Tracks --> Sort["Optional Sortformer tracking"]
    Tracks --> Separation["Conditional SepFormer / VoxLock rescue"]
    Classic --> Draft["Independent source-timed provisional caption"]
    Vox --> VAD["Silero VAD"]
    Separation --> VAD
    Tracks --> VAD
    Draft --> VAD
    VAD --> Encoder["SraVaani 1.0 ONNX encoder"]
    Encoder --> Language["Bengali / Hindi / English language probe"]
    Encoder --> CTC["CTC decoder and SentencePiece"]
    CTC --> NeMo["Optional NVIDIA NeMo CTC word spotting"]
    Language --> Text["Multilingual candidates and final decoding"]
    NeMo --> Text
    CTC --> Text
    Text --> Pace["Speech rate, hesitation and pause history"]
    Text --> Acoustic["Smart Turn 3.2 and acoustic completion evidence"]
    Pace --> Endpoint["Context-aware endpoint policy"]
    Acoustic --> Endpoint
    Endpoint --> Gate["Speaker evidence and sample-aligned attribution"]
    Capture --> Gate
    Gate --> Review["Provisional / conflict review"]
    Gate --> Final["Completed transcript and evidence"]
    Review --> UI["Local microphone interface"]
    Final --> UI
    Final --> API["Worker event / gateway contract where enabled"]
    API --> Boundary["Independent downstream authorization"]
```

The telephone arrow describes the existing PCM worker contract. The professional
office launcher is a local browser service. Real carrier integration, call routing,
echo and playback behavior need provider-specific testing. A completed microphone
card indicates a display decision and requires independent authorization for a
healthcare action.

## Recognition and timing shared by both architectures

1. The microphone worklet converts the device sample rate to mono 16 kHz PCM.
   The streaming worker can also select a declared caller channel from dual-track
   input. Maintain sample positions and separate language/turn identities.
2. Silero VAD v6 detects speech and supports the pause clock. The SraVaani 1.0
   ONNX encoder produces features for the CTC decoder and the language probe.
   Use the prepared INT8 streaming encoder where compatible.
3. CTC and SentencePiece decode Bengali, Hindi and English speech, including
   mixed-language spans. The decoder can retain raw CTC evidence and apply
   eligible language-specific final rereading.
4. NVIDIA NeMo 2.5.0 contributes CTC word spotting and the context graph. The
   vendored Apache-2.0 modules consume the existing ASR frame scores. Populate
   `assets/context-terms.txt` with independently reviewed vocabulary to activate
   the feature. The default file contains comments only. It uses the SraVaani
   tokenizer and requires no separate NeMo ASR checkpoint.
5. Speaking speed is estimated in words per minute, using detected speech time.
   WPS is WPM divided by 60. Three recognized words and 900 ms of voice are
   required, with usable observations between 45 and 300 WPM. Accepted evidence
   updates the session history with 70% previous rate and 30% new rate.
6. Smart Turn v3.2 estimates acoustic completion. Timing and wording rules
   consider hesitation, pauses, acknowledgments, unfinished clauses and
   corrections. The older adaptive timing policy powers the classic microphone.
   Phase 9G uses the Phase 6B Hybrid G policy, which combines these inputs with
   transcript stability and expected reply context.

Relevant source: [sravaani.py](../sravaani.py), [live decoder](../playback/live_decoder.py),
[turn routing](../playback/turn_routing.py), [NeMo](../nemo_ctc_ws),
[speech pace](../playback/speaking_pace.py), [Smart Turn](../playback/smart_turn.py),
[adaptive pause design](ADAPTIVE-PAUSES.md). Hybrid G resides in the
[Phase 9G endpoint implementation](https://github.com/RoyInnoFission/sravaani-language-switch-demo/blob/36be7171abf89bca8e1c72aef31218f910d97768/playback/hybrid_endpoint.py).

## Professional demo processing (Phase 9G)

The Phase 9G runtime derives from I0/H3 with Hybrid G. Its guided enrollment
requires two eligible solo replies and explicit operator confirmation. Recognition
of setup speech is visible as unverified text. The first reply must establish a
three-second clean continuous reference. A failed reply offers targeted recovery.

After confirmation, the existing template is pinned for the session. Persistent
VoxLock supplies the decoder and endpoint detector. ECAPA-TDNN, WeSpeaker and
Pyannote analyze the original aligned speech windows for attribution. Full
matches can be displayed as completed turns. Partial clean matching coverage of
at least 50% can display marked provisional speech, with clean nonmatches
vetoing that path. The current demo recognizes uncertainty and conflicts, but
background-only false matches remain possible.

After a conflict or sustained suppression and at least 800 ms of aligned quiet,
the recovery logic may clear VoxLock's transient recurrent memory in place.
It preserves the voice reference, stream instance and sample clock. The next
verification interval skips old idle samples already consumed by the decoder.
The engineering view retains sample positions, signal levels and diagnostic
decisions. The demo is available at port 18255 and the engineering laboratory
at port 18254. See the [recovery report](https://github.com/RoyInnoFission/sravaani-language-switch-demo/blob/36be7171abf89bca8e1c72aef31218f910d97768/docs/office-recovery.md).

## Adaptive/classic microphone and source-timed replies

The classic launcher selects AdaptiveGate with caller verification and
independent provisional onset decoding. Its provisional PCM and guarded speech
paths are separate. The renderer reconciles recognized words and completed
turns by original sample positions. The independent caption stream continues
through multiple replies until microphone stop and excludes explicitly
classified competing or playback spans.

AdaptiveGate maintains candidate and alternate voice evidence. Repeated
alternative-voice evidence can mark source-aligned ranges. The renderer holds
such draft words in a clearly labeled local-only review area. Time-stamped
turn ordering and stale-caption exclusion prevent delayed packets from
redisplaying already committed words. Masked-tail cancellation and unresolved
tail status protect against incomplete requests and stale decisions. A
recently warmed recognizer is retained on the initial idle tick.

The optional Sortformer ONNX adapter tracks activity using immutable caller
memory and bounded recent context. Conditional Libri3Mix SepFormer separation
can isolate an overlapping component for independent speaker checks where
the caller is confirmed and conditions permit. The existing VoxLock extraction
profile is available for target-speaker recovery. The alternate dedicated
`--caller-focus` and `--target-only` modes have different gating behavior.
Neither early recurring voice evidence nor a provisional caption establishes
downstream authorization.

Relevant source: [adaptive caller](../playback/adaptive_caller.py),
[segment gate](../playback/segment_gate.py), [source-timed captions](../playback/direct_caption.py),
[speaker tracks](../playback/speaker_tracks.py), [target speaker](../playback/target_speaker.py),
[separator](../playback/separate.py), [renderer](../playback/mic.js) and
[source-timed regression protocol](source-timed-replies.md).

## Complete model and component inventory

| Model/component | Function | Office Phase 9G | Adaptive/classic |
| --- | --- | --- | --- |
| SraVaani 1.0 ONNX encoder / CTC | Multilingual speech recognition | Active | Active |
| SentencePiece | Tokenization | Active | Active |
| Acoustic language probe | Bengali/Hindi/English tracking | Active | Active |
| NVIDIA NeMo 2.5.0 CTC-WS and context graph | Vocabulary context bias | Optional, empty default list | Optional, empty default list |
| Silero VAD v6 (faster-whisper 1.2.1 asset) | Speech activity | Active | Active |
| Pipecat Smart Turn v3.2 CPU | Acoustic completion | Active | Load/configuration dependent |
| SpeakingPace and wording rules | Speech rate and adaptive pause | Active | Active |
| Hybrid G | Endpoint arbitration | Active | Separate Phase 9G implementation |
| ECAPA-TDNN | Speaker embeddings | Active | Supported |
| WeSpeaker ResNet34 | Speaker embeddings | Active | Supported |
| Pyannote segmentation 3.0 | Solo/overlap evidence | Active | Supported |
| Telephone fusion profile | Speaker comparison | Used by office Bank | Optional in other profiles |
| VoxLock 1.3.1 | Target speech extraction | Persistent after confirmation | Conditional / separate target mode |
| NVIDIA NeMo Sortformer ONNX adapter | Speaker activity tracking | Research path in other branch | Available when profile and local graphs are ready |
| Libri3Mix SepFormer ONNX | Three-way separation | Research path in other branch | Conditional overlap fallback |
| WSJ0-3Mix SepFormer and Conv-TasNet | Separation alternatives | Experimental comparison | Benchmark paths |
| Whisper Base | Optional English final verification | Disabled by launcher | Enabled in the classic tested profile when provisioned |
| VANPY ANN/SVR age estimate | Optional diagnostic age range | Engineering only | Diagnostic option |
| ONNX Runtime CPU / numpy / SciPy | Inference and DSP | Required | Required |
| Browser AudioWorklet / HTTP | Capture and streaming transport | Active | Active |
| Speaker-attributed transcript events | Timing and review data | Active | Active |
| Worker HTTP API | Gateway integration | Separate entry point | Separate entry point |

## Provisioning and publication

The Git branches contain source, tests, model manifests and published small
runtime profiles. Large pretrained weights are provisioned separately in the
ignored model directories. Check the model SHA-256 manifests before launch.
The classic checked profile uses `assets/microphone-models.json` and
`verify_microphone.py`; the Phase 9G branch records hashes in
`benchmarks/phase01-models.json`. See [runtime profiles](../assets/runtime-profiles/README.md)
and [separation models](three-speaker-models.md). Use the pinned requirements
and compatible Python/CPU environment.

The Malda recordings, private transcripts, biometric references, review labels,
runtime logs, browser captures and individual embeddings stay local. The
new browser fixtures operate on local public benchmark audio. A separate
voicebot conversation engine, production telephony integration, and complete
human Bengali acceptance validation remain pending.
