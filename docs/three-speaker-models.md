# Three-way separation in the microphone lab

Only the experimental adaptive wideband microphone uses this additional
fallback. Install the Libri3Mix ONNX graph below into the ASR checkout and
restart run_live_test.py. Set SRAVAANI_SEPFORMER=off to disable it. The
model stays local, with SHA-256 verification before ONNX inference.
Use the existing ASR environment with scipy and onnxruntime. Weights are
not in Git.

| Local path | Pinned download |
| --- | --- |
| .local-demo/libri3mix.onnx | [Libri3Mix SepFormer](https://huggingface.co/codebucketsolutions/sepformer-libri3mix-onnx/resolve/5c81d94214440c8acb244e7cc6818b9d7f2dca5e/sepformer.onnx) |
| .local-demo/wsj03mix.onnx | [WSJ0-3Mix SepFormer](https://huggingface.co/codebucketsolutions/sepformer-wsj03mix-onnx/resolve/9b0e207becb3d975dc6891f698708749686ecd41/sepformer.onnx) |
| .local-demo/tas.bin | [Conv-TasNet](https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k/resolve/4d2ee438cee8cc31708770028ab2332287da4f01/pytorch_model.bin) |

The other two files are benchmark-only. Run python -m benchmarks.separation_compare
using the local Kathbath fixtures from side_by_side. Set COMPARE to tas
for the PyTorch 2.8 functional Conv-TasNet adapter. The checkpoint contains
an 8 kHz sample rate despite the 16k repository name. We also tested
16 kHz input. Neither performed well. The adapter is a local implementation
without Asteroid parity verification.

The comparison scores 3 caller roles on the same two 1.5 second windows
of a mono, equal-RMS mixture. Speaker references come from disjoint
recordings. It also runs eight caller-absent comparisons. The candidate
flag measures score thresholds only. The live service additionally checks
source energy and clean speech. Mean SI-SDR change uses the highest mean
speaker similarity output before any rejection. Ground truth is used only
to measure separation. These are correlated development trials.

| Model | Mean SI-SDR change |
| --- | ---: |
| Libri3Mix SepFormer | +6.78 dB |
| WSJ0-3Mix SepFormer | -1.19 dB |
| Conv-TasNet at checkpoint rate | -6.01 dB |
| Conv-TasNet at repository label rate | -9.79 dB |

In this run Libri3Mix took 1.61 to 2.68 seconds per separation on CPU,
excluding speaker checks and transcription. CPU contention affects latency.
A four-second worker deadline limits waiting. Clean speech skips this path.
The fallback is for unresolved overlap of at least one second after caller
confirmation. Weak or ambiguous sources are suppressed. Passing output
can only generate provisional captions, never assistant permission or new
enrollment evidence. Run python -m benchmarks.side_by_side --port 18272
to test final events. The HTTP fixture reuses caller material in the
mixture. It cannot establish novel-phrase accuracy or word error rate.

On the final replay with 1.6 second gaps, all four solo caller clips
produced transcripts and all five bystander-only clips produced none.
The three-way clip produced a separate two-word provisional caption.
Only one word appeared in the earlier solo transcript. The next clean
reply regained verified status. This is partial recovery. A repeated
phrase, provisional output and the small sample prevent any claim of
reliable three-way transcription. The earlier version allowed a single
bystander through. The additional energy test blocks that observed case.
