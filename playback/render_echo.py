"""Bounded single-path render cancellation for synchronized PCM16 tracks."""
import numpy as np
from scipy.signal import correlate


class RenderEcho:
    def __init__(self):
        self.history = np.zeros(3200, np.float32)

    def cancel(self, capture, render):
        x = np.frombuffer(capture, "<i2").astype(np.float32)
        r = np.frombuffer(render, "<i2").astype(np.float32)
        if len(x) != len(r):
            raise ValueError("Render and capture clocks differ")
        if not len(x):
            return b""
        source = np.concatenate((self.history, r))
        self.history = source[-3200:].copy()
        if len(x) < 320 or not np.any(x):
            return capture
        corr = correlate(source, x, mode="valid", method="fft")
        power = np.cumsum(np.r_[0., source.astype(float)**2])
        energy = power[len(x):] - power[:-len(x)]
        score = np.abs(corr)/np.sqrt(np.maximum(1., energy*float(x@x)))
        score[energy < len(x)*32**2] = 0.
        i = int(score.argmax())
        if score[i] < .32:
            return capture
        gain = np.clip(corr[i]/energy[i], -2., 2.)
        residual = x - gain*source[i:i+len(x)]
        if score[i] > .995:
            return bytes(len(capture))
        return np.clip(np.rint(residual), -32768, 32767).astype("<i2").tobytes()
