"""Exploratory speaker-disjoint calibration, never changes production settings."""
from pathlib import Path
import os
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.signal import butter, sosfilt
from benchmarks.caller_calibration import samples
from playback.speech_check import Models
from playback.voice_fusion import combine


def trials(model, groups, phone):
    bank = {}
    for speaker, clips in groups.items():
        bank[speaker] = []
        for pcm, _ in clips:
            x = pcm[:24000].astype(np.float32)/32768
            if phone:
                x = sosfilt(butter(5, [300, 3400], fs=16000, btype="bandpass", output="sos"), x).astype(np.float32)
            v = combine(model.embed(x, None), model.secondary(x), model.center)
            frames = x[:len(x)//320*320].reshape(-1, 320)
            rms = np.sqrt(np.mean(frames**2, axis=1))
            activity = np.mean(rms > max(.001, .1*rms.max()))
            bank[speaker].append((v, len(x)/24000, activity))
    for speaker, rows in bank.items():
        for probe, duration, activity in rows[2:]:
            for other, anchors in bank.items():
                for anchor, length, quality in anchors[:2]:
                    yield (float(anchor.original @ probe.original),
                           float(anchor.joint[192:] @ probe.joint[192:])/.6,
                           float(anchor.joint @ probe.joint), min(length, duration),
                           min(activity, quality), int(other == speaker))


def variants(rows, beta):
    a, b, fused, duration, quality, _ = rows.T
    def blend(z):
        return fused+.2*(1-z)*(b-a)
    return dict(ecapa=a, wespeaker=b, fixed=fused, duration=blend(duration),
                activity=blend(quality), logistic=expit(features(rows) @ beta))


def features(rows):
    a, b, _, d, q, _ = rows.T
    return np.column_stack([np.ones(len(a)), a, b, (a-b)*(1-d), (a-b)*(1-q)])


def evaluate(dev, test):
    x, y = features(dev), dev[:, -1]
    fit = minimize(lambda w: np.sum(np.logaddexp(0, x@w)-y*(x@w))+.1*(w[1:]@w[1:]), np.zeros(5))
    if not fit.success:
        raise RuntimeError(fit.message)
    held = variants(test, fit.x)
    for name, scores in variants(dev, fit.x).items():
        # With 40 development impostors, <=1% requires zero false accepts.
        threshold = np.nextafter(scores[y == 0].max(), np.inf)
        s = held[name]
        target = s[test[:, -1] == 1]
        other = s[test[:, -1] == 0]
        grid = np.r_[np.unique(s), np.inf]
        far = (other[:, None] >= grid).mean(axis=0)
        frr = (target[:, None] < grid).mean(axis=0)
        k = np.argmin(abs(far-frr))
        print(name, "threshold", round(threshold, 5), "FA", sum(other >= threshold), len(other),
              "FR", sum(target < threshold), len(target), "approx EER", round((far[k]+frr[k])/2, 4))


def main():
    dev = samples("32003", {"Rachel", "Ron"})
    held = samples("32005", {"Linda", "Sarah"})
    held.update(samples("32183", {"John"}))
    assert not set(dev).intersection(held)
    for domain in ("wideband", "trained"):
        print(domain, flush=True)
        os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION=domain)
        model = Models(Path("models/speech-selection"))
        evaluate(*(np.array(list(trials(model, g, domain == "trained"))) for g in (dev, held)))


if __name__ == "__main__":
    main()
