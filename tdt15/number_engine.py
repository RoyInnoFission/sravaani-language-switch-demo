"""Offline SraVaani 1.5 inference for isolated numbers. No expected value or session state."""

from pathlib import Path
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "models/sravaani15"


def session(name, threads=1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(MODEL / (name + ".int8.onnx")), opts, providers=["CPUExecutionProvider"]
    )


def mel_bank():
    # Slaney mel scale, area-normalized triangles.
    mel = np.linspace(0, 15 + np.log(8) * 27 / np.log(6.4), 130)
    hz = np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))
    ramp = hz[:, None] - np.fft.rfftfreq(512, 1 / 16000)
    widths = np.diff(hz)[:, None]
    return (
        np.maximum(0, np.minimum(-ramp[:-2] / widths[:-1], ramp[2:] / widths[1:]))
        * 2
        / (hz[2:] - hz[:-2])[:, None]
    ).astype("float32")


MEL = mel_bank()
HANN = np.hanning(400).astype("float32")


def features(samples):
    x = np.array(samples, dtype="float32", copy=True)
    x[1:] -= 0.97 * x[:-1]
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, 200, mode="reflect"), 400
    )[::160]
    spectrum = np.fft.rfft(frames * HANN, n=512)
    power = (np.abs(spectrum) ** 2).astype("float32")
    f = np.log(np.einsum("tf,mf->mt", power, MEL) + 2**-24)
    return (f - f.mean(1, keepdims=True)) / (f.std(1, keepdims=True, ddof=1) + 1e-5)


class Encoder:
    def __init__(self, threads=4):
        self.net = session("encoder", threads)

    def __call__(self, samples):
        f = features(samples)
        x, ln = self.net.run(
            None, {"audio_signal": f[None], "length": np.array([f.shape[1]], np.int64)}
        )
        return x[0, :, : ln[0]].T.copy()
