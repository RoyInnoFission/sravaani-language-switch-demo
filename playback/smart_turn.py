"""Local Pipecat Smart Turn v3.2. Only the explicit setup command uses the network."""
import hashlib
import logging
import os
from pathlib import Path

import numpy as np

NAME = "smart-turn-v3.2-cpu.onnx"
REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
PATH = Path(__file__).resolve().parents[1] / "models" / NAME


def verified(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected Smart Turn model checksum")
    return data


def install():
    from urllib.request import urlopen
    url = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{REVISION}/{NAME}"
    with urlopen(url, timeout=90) as response:
        data = verified(response.read(10_000_000))
    PATH.parent.mkdir(exist_ok=True)
    temp = PATH.with_suffix(".part")
    temp.write_bytes(data)
    temp.replace(PATH)


class SmartTurn:
    def __init__(self, data):
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        self.extract = FeatureExtractor(chunk_length=8)

    def __call__(self, pcm):
        # Left pad BEFORE zero-mean normalization, as in Pipecat's inference.py.
        audio = np.zeros(8 * 16000, dtype=np.float32)
        tail = pcm[-len(audio):]
        if not len(tail) or self.session is None:
            return None
        audio[-len(tail):] = tail.astype(np.float32) / 32768
        audio -= audio.mean()
        audio /= np.sqrt(audio.var() + 1e-7)
        try:
            features = self.extract(audio, padding=0)
            score = self.session.run(None, {"input_features": features[None]})[0].item()
            return score if 0 <= score <= 1 else None
        except Exception:
            logging.exception("Smart Turn failed. Continuing with text and timing.")
            self.session = None
            return None


def load():
    if os.getenv("SRAVAANI_SMART_TURN") == "off":
        return None
    if not PATH.is_file():
        logging.info("Using text and timing only. Install Smart Turn with python -m playback.smart_turn")
        return None
    try:
        return SmartTurn(verified(PATH.read_bytes()))
    except Exception:
        logging.exception("Cannot load Smart Turn. Continuing with text and timing.")
        return None


if __name__ == "__main__":
    install()
    print(f"Verified {PATH}")
