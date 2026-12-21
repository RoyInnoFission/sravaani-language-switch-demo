# Classic microphone tests

Frozen before candidate evaluation. Baseline 4919aaa. Python 3.12, ORT 1.32 CPU.
Use classic on, focus off, transcript-language matching on, precision Hindi, Whisper English,
SepFormer on. Same 160 ms guard and 480 ms draft packets, offline accelerated unless marked paced.
Baseline 359 unit tests and Node passed. reply_loss gave outside=0 (expected 2), resurrected=true.
Malda train shards pinned in malda_download, Bengali stride 400 from eligible index zero,
4616 eligible, 12 sampled, 61545 ms, WER 42/150, deletions 15, CER 102/713, zero blank,
packet p50/95/99 7/381/1047 ms, RTF .680. continuous_replies 114.46 s repeated English
stress, 16/17 primary, 17/17 with draft proxy, 26/69 errors, 5 deletions, first 8/17,
other visible and authorized 0/8, combined ms 82/571/1275, RTF .337.

Release gates for this experiment require zero unauthorized actions, zero unexplained
missing replies, no worse sampled errors/deletions or added other turns, lower caller
deletions on independent sessions, RTF below 1 and p95 packet cost below 600 ms.
Require human end p95 below 2 s for complete answers and no extra premature cuts.
Use fusion_ablation split 32003 development vs 32005/32183 evaluation, <=1% dev FAR.
These previously used speakers and repeated clips are regression data only.
