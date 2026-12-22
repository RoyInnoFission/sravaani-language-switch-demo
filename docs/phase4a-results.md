# Phase 4A measured development aggregates

23 patient sources, 79.62 s, 42 paired trials, 582.44 s elapsed, 3363.8 MiB process peak.

## Nonempty output and patient-only processing cost

|Arm|Patient / 23|Under 1 s / 3|5 s or longer / 4|Other / 5|p50 / p95 ms|Active RTF|CPU s|CPU %|
|---|---|---|---|---|---|---|---|---|
|A|18|2|4|4|103.3 / 385.0|0.062|19.80|399.3|
|B|18|2|4|5|98.6 / 421.5|0.049|15.20|391.9|
|C|17|2|4|4|277.8 / 784.5|0.544|175.16|195.7|
|D|15|2|4|4|251.6 / 1467.4|0.582|208.27|232.4|
|E|2|0|1|0|221.4 / 631.2|0.389|114.06|133.8|
|P|17|2|4|—|95.9 / 433.9|0.051|17.17|426.3|

Patient rows by duration in A/B/C/D/E/P order.

- [0, 300) ms, n=0, 0/0/0/0/0/0
- [300, 500) ms, n=1, 1/1/1/1/0/1
- [500, 1000) ms, n=2, 1/1/1/1/0/1
- [1000, 2000) ms, n=12, 8/8/7/6/0/7
- [2000, 5000) ms, n=4, 4/4/4/3/1/4
- [5000, 31000) ms, n=4, 4/4/4/4/1/4

B spans include first sample on 0 clips and last on 20. They cover 67.1% of input samples.

P spans include first sample on 2 clips and last on 20. They cover 76.1% of input samples.

C versus E gained 15 nonempty outputs and lost 0.

C versus A gained 0 nonempty outputs and lost 1.

D versus C gained 0 nonempty outputs and lost 2.

P versus B gained 1 nonempty outputs and lost 2.

Patient rows with C text but empty E, 15. Raw A available when C empty, 1.

Other rows with C text but empty E, 4. Raw A available when C empty, 0.

## Endpoint diagnostics

600 ms fixed silence opportunities on offline B spans, 10

R produced 3 pause turns and 16 forced stop turns. Smart Turn ran 0 times. Pause policy wait p50 / p95 ms 1694.0 / 1694.0.

C produced 4 pause turns and 16 forced stop turns. Smart Turn ran 18 times. Pause policy wait p50 / p95 ms 514.0 / 1526.6.

E produced 2 pause turns and 2 forced stop turns. Smart Turn ran 18 times. Pause policy wait p50 / p95 ms 514.0 / 571.6.

- insufficient_voice_evidence × 6

- reference_required × 14

- overlap × 1

- other_speaker × 2

Other-speaker guarded turn events

- insufficient_voice_evidence × 1
- reference_required × 2
- other_speaker × 2

## Synthetic conditions

|Stress|Trials|A|B|C|D|E|C / D exact nonempty matches to own clean text|
|---|---|---|---|---|---|---|---|
|quiet|2|2|2|2|2|0|1 / 1|
|fan|2|1|2|1|1|0|1 / 0|
|ac|2|2|1|2|2|1|1 / 1|
|traffic|2|1|2|1|1|0|0 / 0|
|channel|2|2|2|2|2|0|0 / 0|
|speech|2|2|2|2|2|0|0 / 0|
|echo_proxy|2|2|2|2|2|0|0 / 0|

See [protocol and limitations](phase4a.md). Counts indicate availability only.

## Experimental decision

Use C for controlled streaming trials with a separate private provisional channel.
Keep A as a batch reference for diagnosing the one C miss. B had the lowest
active batch RTF and matched A's total availability, but all five control probes
produced text. C recovered 15 of 23 patient rows over E (+65.2 percentage
points) while exposing four of five other-speaker trials. Keep production
authorization unchanged. There is no evidence here that more text means
more correctly recognized Bengali words.

Do not adopt D or blanket 125 ms padding. D lost two original outputs, raised
tail latency and had no nonempty advantage over C on any synthetic condition.
Competing speech and echo both changed every clean C and D reading.
Only two targets supplied the synthetic tests. Other-speaker probes reused
four distinct source recordings. These small, dependent samples cannot
establish generalization.

C and adaptive-only R each returned text on 17 patient recordings. The single
extra pause closure in C occurred on the longest recording. Natural endpoint
accuracy and the need for Smart Turn remain unresolved. No independent
Bengali text or turn-boundary labels were available. Test with the blind
panel and consenting live speakers before selecting a frozen architecture.
