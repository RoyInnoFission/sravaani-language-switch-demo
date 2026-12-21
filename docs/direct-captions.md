
## Live captions independent of speaker verification

1. At b32a8d8, TurnStream.feed replaces original audio with gate output before the browser decoder sees it. The 18.93 s report recorded six failures, zero passed samples and no references. Only the final duration failure is known. Reproduced the zero-output mechanism with synthetic short regions. Telephone worker has no browser preview. One regression test passed.
