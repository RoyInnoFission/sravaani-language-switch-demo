# Official ASR integration decision

Main combines the source-timed adaptive microphone from the evening development
branch with the Phase 1–6A work. The official microphone launcher remains
`python run_live_test.py --classic-mic --port 18284 --open`. The adaptive
telephone worker is documented in the project README.

The validated software improvements are available alongside the diagnostic
laboratory. No speaker threshold, model weights, or default endpoint
policy changes are required for this integration. The laboratory uses
independent sessions and must not be used as an assistant-action authorization
path.

## What moved to main

| Area | Evidence and integration decision |
| --- | --- |
| Phase 1 transport | Sample ledger, ordered final microphone drain, duplicate/retry accounting and capture-clock checks. The original software tests passed. Merged as transport and optional diagnostics. |
| Phase 1B–2B enrollment and verification | Diagnostic enrollment probes, bounded wait experiments and speaker-score analysis. Published benchmark tools and results are available on main. Timing changes remain opt-in given the limited reviewed speaker panel. |
| Phase 3A VoxLock | Original streaming evaluation and source disjointness checks; persistent extraction remains a conditional component in the classic stack. |
| Phase 4A–4B | The minimal SraVaani/Silero/Smart Turn core and live replay laboratory. C returned text in substantially more patient windows than guarded E, but exposed other speakers. Keep the classic guarded delivery and provisional text separation. |
| Phase 5A–5B | Speaker-model ablation, sample-aligned routing traces and model cost profiling. Existing dual speaker checks are retained. Matched-original rereading is restricted to the explicitly traced laboratory path. |
| Phase 6A | Optional endpoint comparisons A–F. Smart Turn and acoustic-plus-pace each kept 12 of 14 reply windows intact and found all 14 expected boundaries. The source-timed classic workflow retains its existing adaptive Smart Turn and pace policy. |
| Source-timed microphone | Continuous independent provisional captions; timing-aligned revisions and exclusions; alternate-voice evidence; separate authorization. Existing classic launcher and adaptive worker remain the official integration entry points. |

Read the [transport report](phase01.md), [verification scheduling report](phase2a.md),
[VoxLock report](phase3a.md), [minimal ASR results](phase4a-results.md),
[speaker ablation](phase5a-results.md), [streaming results](phase5b-results.md)
and [Phase 6A results](phase6a-results.md) for the test conditions and limitations.

## Research retained separately

The original [Phase 6B Hybrid G branch](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/2c7e3054db3d54dd58cda2e5fd4ab04dc0d980c0)
and the [Phase 9G branch](https://github.com/RoyInnoFission/sravaani-language-switch-demo/tree/36be7171abf89bca8e1c72aef31218f910d97768)
preserve their complete source and history. The Phase 6B controlled panel had
four missed independent boundaries with G versus zero with Smart Turn plus
pace, and median text return of 1.92 seconds versus 1.17 seconds. G reduced
premature cuts in the repeated pause tests. Its independent-reply separation
and latency tradeoffs keep it in research.

Phase 7–9 tests used Hybrid G orchestration. Their guided-enrollment UI,
reference lock, provisional display experiments, memory recovery and
exact-cache benchmark depend on that orchestration. They require independent
porting and paired validation before adoption in the classic path. In
particular, the controlled recovery demo passed three clean return replies
but also admitted a background-only passage. This integration keeps the
recorded results and branch available without introducing that false acceptance
as official behavior.

All large weights, clinical recordings, private recognition output and
individual speaker templates remain local. Model provisioning, actual
telephone transport, background-speech rejection and natural Bengali
acceptance tests remain release criteria.
