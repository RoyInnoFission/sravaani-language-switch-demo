# Guided microphone recovery

9B and 9C advanced the prompt after counting an opening turn even if no valid first reference existed. Two attempts exhausted the opening state. 9C also suppressed every preview before activation and collapsed recognized setup cards. The old stage alone cannot distinguish a failed first sample from a failed second. A review link means nonempty recognition, without evidence of accuracy.

## Operator procedure

Speak alone for one continuous four-to-six-second sentence using fictional details, then pause. Wait for reply two and give a separate sentence. Check the unverified setup cards and confirm only if the accepted pair was yours alone. Stop and start over if unsure. No setup words are included in caller copy.

A failed first reply immediately pauses setup. Retry explicitly. Insufficient solo evidence on reply two permits a new second reply. Inconsistent voices require both again. Audio before the retry sample boundary cannot supply the new reference. Confirmed sessions keep their existing reference lock and extracted route. There is no change to model weights, thresholds, Hybrid G or the post-enrollment preview and final checks. Uncertain recognized turns remain available for separate inspection.

The engineering office trace now includes sample positions, word counts, setup reasons and terminal causes when received. It does not log recognized strings or audio. A lost client connection may still leave only a server timeout.

## Local checks

Run python -m benchmarks.guided_compare ROOT and repeat with --current in a fresh offline process using the authorized development environment. The historical comparison loads pinned playback code from local Git. Three natural development clips are separated by artificial four-second gaps. This is neither a continuous call nor the failed operator recording.

| Build | Nonempty draft packets | Events with words | First decision |
|---|---:|---:|---|
| 9B | 73 | 3/3 | Asked for second despite inconsistent first |
| 9C | 0 | 3/3 | Same |
| Repair | 40 | 3/3 | Explicit retry at first failure |

9B and 9C returned identical final text and boundaries. The repaired run stayed paused after the first rejection, so later speech did not become reference material. The second boundary advanced 300 ms with no second-question context. Starting the same replay at the last long speech region of reply one reached manual confirmation with 46 draft packets. This offline crop tests sensitivity to the opening span. It is never selected automatically. No human confirmation or word accuracy is inferred.

Edge with python -m benchmarks.studio_browser --retry used a fictional English microphone fixture and real local inference. A short opening triggered restart, two fresh replies reached confirmation and the test clicked confirm. One clean turn completed, a different voice produced zero live draft words and one uncertain review card with 30 words. Zero raw samples were routed after activation. This demonstrates residual leakage and the importance of attribution checks. It cannot establish Bengali operator reliability, overlap suppression or short-reply recall.

The standard unittest discovery run passed 429 tests and both JS suites passed. Run tests separately from benchmark environment overrides. Forcing trained fusion into the mock suite caused 19 setup errors because its fake speaker checks have no model directory.
