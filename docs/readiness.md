# SraVaani development log

Starting point abc8c52297864802bd5db43a0c7d63c857998b62. Each section continues the preceding experimental commit. Use the offline PowerShell environment in [7B](phase7b.md) with the same authorized development root. All benchmark modules run as `python -m benchmarks.MODULE $root`. Numeric checkpoints live only in .local-demo/readiness. Use a single model process. On Windows each test checks the lesser of physical and commit headroom between blocks. The first 7C run failed with an ONNX allocation error. Releasing the idle 7B server allowed a complete rerun.

## 7C · Integration

Run paired. Two independent listening observations remain encouraging for intelligibility. The later 50.77 s take had nine endpoints including three empty. The retained browser take was deliberately left untouched. No local rating trace was available. Causes of those events are unresolved. The 7B short empty event occurred without extraction. Retain G and report empty boundaries separately without finalizing blank turns. Preserve uncertain words. An operator must confirm the two isolated guided candidates before live enrollment. This does not authenticate the speaker. A competing person answering both questions is still a risk.

Same reviewed telephone caller, disjoint designated references, different-speaker control and derived 0 dB mixture from 7B. Word counts only. Independent streams start at the exact test sample with the same trailing silence except the hard stop. The persistent stream includes the preceding timeline.

| Source | Raw | Extracted fresh | Peak norm | +3 dB | Fresh hard stop | Persistent H3 |
|---|---:|---:|---:|---:|---:|---:|
| Caller |7|6|6|7|7|5|
| Other |8|8|8|8|8|10|
| Mixture |4|5|5|5|3|4|

All produced one card. All independent readings differed from the persistent text. Reset changes framing as well as decoder history. The bounded upward peak control selected unity throughout. Boosting did not clear the competitor. No gain or filter promoted. At 500/1000/1500 ms the clean caller had 1/0/1 eligible raw windows and 1/0/0 extracted. Only the raw 1500 ms matched. On the mixture one eligible extracted 500 ms window matched despite competing speech. No other-only window matched across 13 eligible raw and 12 extracted comparisons. Requiring multiple clean hits would lose the clean caller. Do not accumulate a positive identity from unrelated turns. The negative and positive controls each reuse a single utterance. Independent recognition, role and endpoint validation remain open. Two classification tests passed. Next run recognition probes with H3 frozen.

## 8A · Recognition

From 997e08f run recognition. The blind development manifest has 0/20 approved references. The independent holdout remains sealed. Six inputs include clean, competitor, derived mixture and three brief clips. Each variant produced text on five. G raw, disabling Bengali precision, mixed CTC and mixed CTC with 250 ms tail each gave three Bengali-script, two Devanagari and zero mixed-script outputs. The alternatives agreed with G on 4/6, 3/6 and 3/6 respectively including blanks. Forced Bengali gave five Bengali-script outputs and agreed on 1/6. This constrains the alphabet and can lose English. NFC would change zero G readings. Direct CTC bypasses streaming segmentation, so only compare tail vs mixed or bn vs mixed as single-factor changes. See 7C for extracted speech. The direct word spotter was inactive. No vocabulary substitutions, script rewriting, entity structuring or normalization applied. Retain original text. WER, CER, caller deletions, competitor insertions, doctor/date/time/number, acknowledgments and switching accuracy all unmeasured. Next obtain independent approved labels before selecting any decoder change. Proceed independently to paired timing.

## 8B · Paired speed

From 1728e03 run pace. Intel Core 5 120U, 10 cores, 12 logical processors, 16 GiB installed at reported speed 3200, 16027 MiB usable. Initial physical availability 2462 MiB. Headroom below is minimum of available physical and commit memory in MiB. ONNX Runtime 1.32 CPU, four ASR threads, two VoxLock threads, single-thread speaker sessions, OMP 1. Only CPU and Azure providers advertised. No external provider used. No OpenVINO or iGPU execution path tested. Retained existing INT8 VoxLock. No new precision conversion or dependency. Thermal counters unavailable. SraVaani stays loaded, isolation state is fresh per take. Two 12-entry take-local caches reuse exact speech region inputs and speaker inspections with matching options. No cache of stream transitions or identity decisions.

Same 34.95 s opening, clean caller and other-only control paced in 160 ms packets. R = I0. C = cache candidate. CPU per logical core, peak approximately 800 ms or longer sampling. Delays in ms as p50/p95/max. Queue is dispatch lateness. Delivery from detected offset to server return includes policy wait and backlog. Active and paced RTF exclude initialization. Four endpoints each. Browser transport excluded.

|Run|CPU avg/peak %|MiB peak/headroom|RTF active/paced|Queue|Packet|Decision work|Finalize|Delivery|
|---|---|---|---|---|---|---|---|---|
|R|313/876|3106.2/1594|0.721/1.001|24/2535/3652|54/359/2273|5/7/7|479/690/700|2520/4233/4534|
|C|305/891|3106.3/1567|0.685/1.001|1/1918/2834|53/325/1979|6/8/8|404/667/689|2374/3542/3747|
|C|298/863|3106.7/1577|0.675/1.001|1/1892/2838|53/321/1983|5/7/7|374/664/688|2341/3516/3724|
|R|304/885|3107.6/1553|0.7/1.001|1/2230/3340|52/342/2115|5/9/10|386/669/690|2372/3981/4262|

|Model wall ms including nested calls|R1|C1|C2|R2|
|---|---:|---:|---:|---:|
|voice init|212|168|147|141|
|Silero|1870|1626|1674|1911|
|SraVaani encoder|8419|7823|7645|8274|
|SraVaani ctc|159|184|178|194|
|decode routing crops|2749|2850|2722|2897|
|decode caption|3250|2918|2887|3038|
|decode span|1362|1182|1175|1298|
|Smart Turn|394|345|364|342|
|decode bn proposal|6327|5949|5738|5933|
|decode bn onset|1344|1184|1169|1365|
|pyannote|778|732|694|766|
|ECAPA|2240|1813|1869|2063|
|WeSpeaker|984|902|901|1009|
|decode bn early|1249|1046|1008|1055|
|decode en check|0|0|0|0|
|decode bn precision|1329|1227|1215|1234|
|Vox init|129|100|113|96|
|Vox enrollment|27|25|34|26|
|VoxLock|7864|8274|8068|7710|
|fusion|5|6|5|4|

All waveforms, texts, detected offsets, end samples and whole-card statuses matched. Each C reused 95 VAD and two speaker inspections. Active RTF averaged 0.680 vs 0.711. Both orders improved p95 delivery but neither met the target. Warm-up, host load and tiny sample size limit interpretation. RTF including intentional pacing approaches one by construction. No evidence of sustained growth over these four runs, insufficient for leak or long-call certification. Keep I0 and offer C as an engineering option only. Diagnostics like I4 stay off the demo path. Next test narrowband sensitivity.

## 9A · Telephone and dialogue

From a81a774 run telephone_stress and python -m unittest test_readiness. Four tests passed. Real reviewed mono 8 kHz sources at the established 16 kHz model rate, two designated openings, clean caller, other alone and synthetic mixture. Three runs used original, additional synthetic 8 kHz analytic mu-law 256-level round trip, or variable test levels (0.1, 1.4 clipped, 0.5). Each produced two anchors, activation at 7.84 s, five cards with text, zero empty, zero whole-card speaker matches. All cuts identical under companding. The final mixed endpoint shifted 32 ms earlier under variable levels. Card counts cannot measure word error. A strict whole-card check fails to finalize genuine speech in these conditions. Do not relax it to pass the demo. No live carrier, echo path, provider playback or bit-exact codec claim.

Rehearsal simulates a prior prompt, slot precedence, interruption of simulated playback, provisional drafts, revision history and requests for clarification. Doctor and time revisions remain separate literal strings. No real dialogue integration, booking or medical decision. Endpoint context is simulated in the lab. Repeated confirmations are separate turns. Next test microphone transport and session isolation independently of provider integration.
