# English in the existing SraVaani pipeline

English uses the existing SraVaani ONNX encoder, CTC decoder and tokenizer. The new trained component is a three-class **language identification probe**, not a newly trained speech recognizer. The original two-class checkpoints remain available. This is a local research integration, not a production qualification.

## Architecture inspected

The local repository is `RoyInnoFission/sravaani-language-switch-demo`. The main application was inspected at `Subhajit53/voicebot-AI-agent`, revision `d4bba2c074da8b1227bf8d4f82fd7a95c7610bf5`.

The application already accepts English in `language.py`, the browser, and `asr_worker.py`. Its deployed worker uses the published SraVaani TDT wrapper, with `LanguageJoint` restricting script logits. The caller selects a fixed session language. Bengali also allows Latin words. `session.py` calls `recognize_phone_aware`, which sends 16 kHz PCM16 to `/transcribe?language=...`, and may request a second `field=phone` candidate. Qwen and Maya use the selected session language. Audio endpointing, conversation state and booking controls sit outside ASR.

The separate switching demo originally constrained CTC to Hindi/Bengali and used a binary linear probe. Both its file and microphone paths now accept `hi`, `bn`, and `en`:

```text
16 kHz mono PCM -> overlapping 1.28 s crops -> existing SraVaani encoder
                                                |             |
                                      2048-D pooled features  existing CTC
                                                |             |
                                      trained hi/bn/en probe  script token masks
                                                |             |
                                         3-state Viterbi -> caption spans
```

Live decisions have a 480 ms grid and need future context; this is incremental windowed inference, not a native streaming model. Partial spans can revise. The file acoustic CLI uses the historical 240 ms grid. Silence supplies no transition evidence. Final microphone spans also require Silero speech activity. Its input uses a bounded level adjustment to avoid rejecting quiet speech; ASR uses the original PCM. The original script-vote CLI also supports English, but Latin script alone cannot distinguish English from other Latin-script languages.

## Research used

| Source | What informed this integration | Limit of the comparison |
| --- | --- | --- |
| [Pulikodan et al., SraVaani 1.0](https://arxiv.org/abs/2608.08235), [official model card](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) | Reuse the FastConformer encoder and existing multilingual decoder; the model card lists English. | Published model results are not this laptop's ONNX CTC results. |
| [Liu et al., Aligning Speech to Languages to Enhance Code-switching Speech Recognition](https://arxiv.org/abs/2403.05887) | Use local acoustic language evidence rather than one language decision for an entire mixed recording. | This implementation is a pooled linear probe; it does not reproduce their jointly trained language-alignment loss or their Mandarin-English experiments. |
| [Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision](https://arxiv.org/abs/2212.04356) | A pretrained multilingual recognizer is a sensible baseline before training another ASR model. The existing Whisper comparison backend remains usable. | We did not replace SraVaani with Whisper or measure a Whisper English baseline here. |
| [Conneau et al., FLEURS](https://arxiv.org/abs/2205.12446), [dataset](https://huggingface.co/datasets/google/fleurs) | Public English speech with separate official train/dev/test partitions. | Read speech and synthetic joins are not natural telephone code-switching. |
| [Javed et al., IndicSUPERB](https://arxiv.org/abs/2208.11761) | Retain the existing Kathbath Hindi/Bengali training data and speaker exclusions. | Different corpora for English and Indic languages can confound language with recording conditions. |

## Training and reproduction

`train_multilingual.py` fits balanced multinomial logistic regression on frozen encoder features. There are 75 training recordings per language, with at most eight active crops per recording. Standardization is folded into the saved affine weights. The three-class weight matrix is 2048 by 3. Its English-versus-Indic log odds are combined with the original Hindi/Bengali probe's log odds. The original sensitive Hindi/Bengali transition cost remains 4; a separate English transition cost is selected on development controls and six synthetic development joins. No encoder or ASR decoder weights are updated.

The first three-class-only run lost short Hindi/Bengali switches and the old volume floor discarded quiet English clips. Its report and checkpoint are retained as `assets/english-evaluation-first-pass.json` and `assets/probe-first-pass.npz`. This motivated the compatibility and quiet-speech fixes. The final run reuses those test clips as regression data, so it must not be presented as a fresh blind test; numerical cost selection still uses development data only.

English source data is from Google FLEURS (`en_us`, CC BY 4.0). `assets/english-sources.json` records source names, split, reference transcript, URL and converted WAV checksum. Hindi/Bengali use the existing Kathbath fitting and calibration split. `assets/probe-hi-bn-en-fit.json` records training IDs, window counts, cost-selection results and checkpoint checksum. This is a small pilot with corpus confounding, not a general-purpose language identifier; unsupported languages can be forced into one of the three classes.

Run from this repository with the existing SraVaani files in `models/sravaani_onnx`:

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-training.txt
# On a fresh checkout, fetch the historical Kathbath fitting audio first:
.venv/Scripts/python.exe .local-demo/acoustic-experiment/data.py --from-manifest
.venv/Scripts/python.exe english_data.py
.venv/Scripts/python.exe train_multilingual.py
.venv/Scripts/python.exe evaluate_multilingual.py
.venv/Scripts/python.exe -m unittest discover -v
```

Training writes only the new three-language checkpoint; it does not overwrite `probe.npz` or `probe-dev-f1.npz`. `english_data.py --refresh` refreshes the downloaded English subset. The downloader selects the first eligible archive entries, so preserve the published manifest/checksums to audit future downloads. Reproduction requires the existing historical `fit.json` and Kathbath manifests in `.local-demo/acoustic-experiment`.

## Use

```powershell
# Starting language can be en, hi or bn; subsequent routing is automatic.
.venv/Scripts/python.exe demo.py --input en your-16khz-mono.wav --json result.json
.venv/Scripts/python.exe acoustic_classifier.py --input en your-16khz-mono.wav --json acoustic-result.json
.venv/Scripts/python.exe playback/live_server.py --open
```

The microphone has an English starting-language option. The recording replay tab still contains the original 18 Hindi/Bengali fixtures and their historical outputs; it is not an English evaluation display.

## Main voice-bot integration

`voicebot_worker.py` supplies the main bot's existing `/health` and `/transcribe` contract. It binds only to loopback and uses one model instance under a lock. It validates input size, sample alignment and language; busy inference returns HTTP 503. Each request creates its own stream, so caller state cannot leak across requests. It returns the original session language plus separately labelled recognition `spans`. The phone alternate uses unmasked CTC and leaves digit reconciliation to the existing gateway.

```powershell
.venv/Scripts/python.exe voicebot_worker.py --port 8104
```

On the deployment host, provision the same repository, requirements, ONNX files and probe; use its Python executable to start the worker. Point a **candidate** voice-bot configuration's existing `asr_url` at `http://127.0.0.1:8104`. The server must run on the same host as the gateway. No gateway code or database migration is required. Restore the original `asr_url` to roll back. The TDT worker and this CTC worker are different decoders; matching the HTTP schema does not establish equivalent accuracy or timing.

This does not change the bot's Qwen/Maya response language mid-call. That is a separate conversation policy and is deliberately preserved. The main repository requires its application tests, inference and builds to run on the VM. No production configuration or live service has been changed by this integration. Before deployment, run its phone-recognition, voice, background-listening and concurrent-session checks against this worker on that VM.

## Validation artifacts

Measured on this laptop on 10 December 2026:

| Check | Final result |
| --- | --- |
| Unit and HTTP contract tests | 26 passed |
| English controls | 12 recordings; 0 false switches; 70/265 word errors (26.4% WER) |
| Hindi controls | 2 recordings; 0 false switches; 1/24 word errors |
| Bengali controls | 10 recordings; 3 false switches; 14/118 word errors |
| Synthetic joins within ±0.5 s | 1/6; all six exercised through incremental PCM requests |
| Natural Hindi/Bengali regression switches | 5 matched, 5 unmatched predictions, 5 missed references |
| Original live implementation comparison | Exactly the same switch events on all 18 Indic fixtures |

The comparison uses the actual microphone code from `d009ee8f4a4e551aae61c10d78c8821514bf792a`, not the earlier offline classifier results. The existing live baseline itself has three false switches on the controls and matches 5/10 natural switches at ±0.5 s. The new English gate preserves those events; it does not solve those existing errors. Reproduce with `python compare_live_baseline.py`. This comparison reuses the common encoder/decoder and compares the frozen live routing implementation.

English now produces nonempty transcripts on all twelve controls. The initial 200/265 English word errors included quiet recordings rejected entirely by the old volume floor. These are regression measurements after addressing that failure. English number spellings versus reference digits also count as errors under the existing normalization. No claim of production readiness or sub-second switching reliability follows from these results.

`assets/english-evaluation.json` records per-file transcripts, switch times, word errors and checkpoint hash. It scores twelve English controls, the twelve existing Indic controls, six directed synthetic joins (through the incremental stream API), and the six existing natural Hindi/Bengali recordings. The latter are regression fixtures already used in earlier development, not a newly blind benchmark. A join matches only when the direction is right and the boundary is within 0.5 seconds; missing and extra transitions must also be inspected. Word error rate uses the repository's punctuation/case normalization. Test samples are not used to tune the checkpoint.

Indian English accents, genuine within-speaker English insertions, numbers, hospital names, background noise, 8 kHz telephone channels and GPU deployment latency still need representative evaluation before production rollout.
