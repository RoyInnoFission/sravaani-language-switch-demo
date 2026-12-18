# Bengali word context statistics

`bn-context.npz` contains word frequencies and pruned word-pair counts derived from [Bengali Wikipedia contributors, Wikimedia November 2023 dump](https://huggingface.co/datasets/wikimedia/wikipedia/tree/main/20231101.bn), shard `train-00001-of-00002.parquet`. [History and authorship](https://bn.wikipedia.org/). The derived data are provided under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). This notice applies to the statistics file.

The source SHA-256 is `47c0095c58d6595f68d4bccc257ae6646f27a4669a7d259369c11626bd39565a`. The derived SHA-256 is `825a3896e42d93aafc9ff976ffd1102206f530594bd76dd769641bf4817118b7`.

The builder normalizes Bengali words to NFC, discards tokens seen fewer than eight times, and retains word pairs with at least four occurrences. The alphabetically unmodified vocabulary is indexed by frequency. Zero is reserved for unknown tokens. The first index occupies the high bits of each sorted 64-bit key and the second index occupies the low 18 bits. No audio references are used as input.

Set `SRAVAANI_BENGALI_PRECISION=0` before starting the player to use the preceding Bengali decoder. The full-precision model is loaded once on demand or during startup in the dedicated player. It reads the existing local SraVaani ONNX files.
