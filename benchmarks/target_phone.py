"""Band-limited stereo replay. This cannot validate actual telephone calibration."""
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf

from playback.speech_check import SpeechChecks
from playback.turn_routing import TurnModel
from voicebot_worker import WorkerStreams


def clip(name):
    root = Path(".local-demo/gold-eval-2026-12-18/cases")
    x, rate = sf.read(root/f"MTG_32000-Rachel-{name}.wav")
    assert rate == 16000
    x = sosfilt(butter(5, [300, 3400], fs=rate, btype="bandpass", output="sos"), x)
    return np.clip(x*32768, -32768, 32767).astype("<i2")


def stereo(name):
    x = clip(name)
    agent = np.resize(clip("other-00"), len(x))
    return np.stack((x, agent), axis=1).tobytes()


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_TARGET_ONLY="on",
                      SRAVAANI_CALLER_FUSION="trained")
    streams = WorkerStreams()
    streams.speech_checks = SpeechChecks(Path("models/speech-selection"))
    streams.enroll("call", stereo("enroll-00"), "caller_left")
    model = TurnModel()
    for name in ("other-00", "genuine-00", "brief-00", "other-01", "other-02", "other-03",
                 "genuine-01", "genuine-02", "brief-01"):
        data = stereo(name)
        for i in range(0, len(data), 10240):
            streams.feed(model, name, i//10240, data[i:i+10240], False,
                         call="call", channel_layout="caller_left")
        result = streams.feed(model, name, (len(data)+10239)//10240, b"", True,
                              call="call", channel_layout="caller_left")
        print(name, bool(result.get("text")), flush=True)


if __name__ == "__main__":
    main()
