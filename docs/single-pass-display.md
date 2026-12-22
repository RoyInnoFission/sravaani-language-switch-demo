# Office demo with one speaker check

This experimental branch removes the second speaker veto from previews and completed turns in the local office interface. It retains the first speaker comparison across all eligible windows, the enrollment lock, VoxLock and Hybrid G. Completed matches can include other voices and are included in Copy transcript with a warning. Never use them for identity or assistant authorization.

## Edge exercise

Run python -m benchmarks.studio_browser with the existing local fictional English fixture. The previous 9C run and this run used the same source fixture but slightly different browser sample alignment. Counts describe displayed turns, not recognition accuracy.

| Scenario | 9C completed | Single check completed |
|---|---:|---:|
| Seven clean turns before competition | 6 | 7 |
| Other voice alone | 0 | 1 |
| Three overlap scenarios | 0 | 0 |
| Short reply after competition | 0 | 1 |

The other voice produced a 30-word false match and up to 14 live draft words. All three overlap scenarios had brief previews before conflict decisions. No raw samples were routed after activation. Enrollment persisted. Human Bengali performance remains unverified. This branch fails the background-only acceptance criterion.

For the previous stricter display use the 9D checkpoint 0c9d255ffc77c51fe2659d9caae3d23325827bee.
