# Replaying the Bengali pause tests

These scripts use the local SraVaani runtime, the verified Smart Turn model, the Bengali precision model and the same automatic language settings as the browser. Install the repository dependencies and models first. The benchmark also needs pyarrow and rapidfuzz. The public [BanSpeech corpus](https://huggingface.co/datasets/nahida39/banspeech) supplies Bengali speech with human transcripts under CC BY-NC 4.0. Check its terms before downloading. Keep evaluation material local. No recordings are included here.

## Prepare the panel

Use the Python environment for this project and run the following from its root.

```powershell
python -m playback.smart_turn
python benchmarks/prepare_bn_pauses.py --download
python benchmarks/prepare_bn_pauses.py --download --talk
```

The preparation step pins the corpus revision, verifies the Parquet checksums and checks the ordered list of decoded PCM hashes. It keeps mono 16 kHz clips between 1 and 12 seconds with a detectable speech region. The interview and classroom lecture shards yield 810 indexed clips under the ignored folder `.local-demo/bn-turn`. The talk-show shard yields 704 separately indexed clips in its `talk` subfolder. If the files are already present, omit `--download`. For a paired test use the same prepared index on both versions.

## Run and score

Run the two replay commands on each ASR build with a different tag per build. The tools create new files exclusively to avoid overwriting an earlier run. Use the same computer on AC power, with a warm model and no competing benchmark. Each case starts a fresh stream. Running both commands on the same build measures repeatability.

```powershell
python benchmarks/bn_pauses.py trialA
python benchmarks/bn_followup.py followA
python benchmarks/bn_followup.py talkA --talk
# Run with the second ASR version
python benchmarks/bn_pauses.py trialB
python benchmarks/bn_followup.py followB
python benchmarks/bn_followup.py talkB --talk
python benchmarks/score_bn_pauses.py trialA trialB
python benchmarks/bn_followup.py score followA followB
python benchmarks/bn_followup.py score talkA talkB --talk
```

The historical baseline was the working copy immediately before the Bengali update. It already contained the previous adaptive pause work. Its source snapshots are stored locally under `.local-demo/bn-turn/before`. A clean checkout of the older Git commit alone will give a different baseline. For the follow-up run both versions shared a warmed model with the first version alternating by case. The local runner checked the hashes of the saved source files. The two standalone commands above can also be used for future builds.

## What each test measures

- **done** uses a wall clock. After each 160 ms packet, the next packet can shorten to meet a pending endpoint or grow if processing falls behind. Latency starts at the last speech sample estimated in an offline pass of the same voice detector on the source clip, with half a second of trailing silence. It ends when the streaming API returns a nonempty final transcript. An early end more than 200 ms before the estimate, a split, a missing final or an explicit stop fails. The under-one-second rate counts every trial. Percentiles use valid deliveries and linear interpolation. This timing includes processing and queued packets. It excludes browser rendering, network transport, speech generation and the chatbot.
- **open** uses a locally judged unfinished excerpt with added trailing silence. A single nonempty pause final must land strictly more than 2 seconds after the offline speech end. This tests willingness to wait. No continuation is played.
- **natural** uses every eligible unedited recording with an internal detected gap of at least 320 ms, at least 700 ms of context before the gap and at least 500 ms after it. **extended** inserts enough zeros in that same gap to make it 2 seconds. The scoring rule requires exactly one nonempty automatic final with detected speech after resumption and an endpoint no more than 200 ms early. A gap inside a clip may separate two sentences.
- **separate** concatenates two complete clips with 1.3 seconds of silence. Two nonempty pause finals must be returned. The first endpoint must land between 200 ms before the first speech end and the start of the second clip. This control checks whether longer waits merge distinct replies.
- **continuation** uses disjoint pairs of consecutively numbered source excerpts selected by reading their reference text. Inserted silence makes the time from the first speech end to the second onset 2 seconds. The same single-final rule applies. The extra word check requires at least one exactly matched reference word on each side in an edit-distance alignment. It is a weak check against losing an entire half. It cannot establish transcript correctness.

Only **done** uses real-time pacing. The other cases run on the audio clock without sleeping. Audio is followed by up to 4.5 seconds of zeros. No text labels reach the recognizer. WER sums word insertions, deletions and substitutions over reference tokens after Unicode NFC normalization, case folding, and replacement of punctuation with spaces. Split transcripts are joined in order for this separate quality check. Miss IDs in the summary are zero-based indices into the sorted local source list.

The initial development split contains every fourth ordered entry in each text list starting at zero. The rest of the first panel informed the second revision. The 80 follow-up clips were held back until the second revision, then informed the final changes. Treat both as comparison sets. A third panel contains 60 clips from two talk-show programs. This was reserved for final evaluation. Clips can share speakers and programs. No annotator identified actual moments of thought or confirmed speaker identities.
