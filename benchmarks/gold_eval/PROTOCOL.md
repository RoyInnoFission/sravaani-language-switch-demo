# Frozen public gold-reference evaluation

18 December 2026. Evaluate the existing ASR without training, model changes or threshold selection on these results. This is a new local evaluation, not a claim that upstream pretrained networks have never encountered a source.

## Sources

The primary conversation source is Microsoft's NOTSOFAR evaluation release `240825.1_eval_full_with_GT`, repository revision `ba8fd0f034ce185fe4d24f47e53b4b8194795f07`. The fixed meeting IDs are MTG_32000, MTG_32006, MTG_32183 and MTG_32022: the first lexicographic meeting in each publisher-labelled condition #NaturalMeeting, #DebateOverlaps, #Music and #TransientNoise=high. Download their human reference transcripts, metadata, close-talk channels and one distant single-channel recording (`sc_meetup_0`). This is a four-meeting panel, not the full official challenge. Report participant overlap where metadata permits it. Before inference, the acquisition panel was amended from the first four IDs to these condition representatives using metadata only; no predictions were available or consulted.

Use OpenSLR 104's published MUCS 2021 blind-test archive for Bengali–English and Hindi–English recognition. Fix a deterministic sample from each language before inference; report the exact IDs, durations and human reference word counts. These are tutorial recordings, not telephone service conversations.

Use DEMAND living-room, cafeteria and traffic recordings for controlled noise-only and mixed-audio tests, and NOTSOFAR's naturally recorded #Music meeting for music. A proposed MUSAN mirror did not contain the advertised music waveform; it is excluded. Preserve source licenses, download checksums and mixing parameters. Constructed mixtures have known source membership but are not naturally recorded noisy calls. A living-room recording is not automatically a verified television benchmark.

AMI was considered and excluded after the local audit found previous AMI evaluation recordings. DAI-ASR-I18N was considered but not used because its access agreement is gated and its conditions restrict speaker/biometric identification.

## Runtime and scoring

Freeze runtime source hashes and the inference configuration before examining predictions. Use the microphone launcher's current automatic language routing, script matching, Hindi precision final pass, English Whisper final pass and trained caller scorer. Keep the optional Bengali consensus disabled, as in the normal launcher. Run Direct microphone and caller filtering separately; caller-only isolation is a separately labelled experimental arm. Do not pool their results.

Feed PCM16 mono at 16 kHz in 160 ms packets through the same production TurnStream/Engine path. Preserve natural gaps. Record provisional captions, accepted/held turns, endpoint audio-clock times, wall processing time, language decisions, voice decisions and JSON metadata. Mark unpaced throughput replay separately from paced wall-latency runs. Do not report offline throughput as caller response time.

Report word error rate as substitutions + deletions + insertions divided by reference words, with all missing outputs counted. Normalize both sides identically with NFC, case folding, punctuation/whitespace handling and apostrophe/joiner removal. Preserve spelling and written-number differences. Character error excludes spaces. Report per-language and per-condition denominators. Whole-conversation overlap order can make ordinary WER ambiguous; report speaker/overlap scopes separately and do not call an approximate speaker attribution metric official tcpWER.

Corpus transcript/speaker annotations are the gold reference for what was said and who said it. Segment ends and word alignments are not independently adjudicated conversational end-of-turn intent labels. Any endpoint metric derived from them is an annotation-based proxy with its exact rules, not a certified >98% semantic EOT pass rate. Source speaker IDs establish dataset speaker attribution, not a verified real-world caller identity.

Use independently designated enrollment speech before evaluating a target speaker, and count enrollment failures. Report genuine acceptance alongside other-speaker acceptance and caller-word preservation. Holding overlap without retaining the caller's words does not count as successful isolation. Report pre-enrollment and post-enrollment results separately.

Before predictions: recognition clips are nonoverlapping annotated utterances of 2–8 seconds with at least four words (up to 16 deterministically hashed choices per meeting). Endpoint proxy success means exactly one accepted/held boundary, no earlier than 200 ms before the annotated utterance end and no later than 1.85 seconds after it. Usable endpoint success additionally requires an accepted transcript. A protected internal pause fails when a boundary precedes the following word; this is a segmentation proxy, not a human judgement of turn intent. Clip replay adds 2.4 seconds of trailing digital silence to permit endpoint decisions. Caller sessions use the first two alphabetical eligible speakers per meeting (at least five nonoverlapping 1–12 second utterances with at least three words), two designated enrollment utterances, then fixed genuine, brief, other-speaker and overlap probes. Caller arms and a fixed latency panel are paced at original audio speed; bulk recognition is unpaced. No forced language hint is passed to the model.

Record all eleven requested requirements in the final scorecard. Mark a requirement unverified if the source lacks the relevant gold label, a connected assistant action log or a physical playback experiment. No synthetic intent receiver or simulated playback flag can establish production intent or interruption reliability. No perfect result is assumed or fabricated.

All original audio, full transcripts and per-speaker traces remain in the ignored `.local-demo/gold-eval-2026-12-18` folder. Publish only scripts, aggregate metrics, provenance and a report unless separately authorized and licensed.
