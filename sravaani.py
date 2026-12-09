"""CPU inference with the official SraVaani 1.0 ONNX encoder and CTC head."""
from pathlib import Path
import unicodedata

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from detector import Observation, RATE


def token_in_language(piece, language):
    low, high = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF)}[language]
    for char in piece:
        if unicodedata.category(char)[0] in ("L", "M") and not low <= ord(char) <= high:
            return False
    return True


class SraVaani:
    def __init__(self, model_dir, threads=4):
        root = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Avoid large graph-rewrite copies of the 1.7 GB encoder on a laptop.
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.enable_cpu_mem_arena = False
        self.sp = spm.SentencePieceProcessor(model_file=str(root / "tokenizer.model"))
        self.blank = self.sp.get_piece_size()
        self.scripts = []
        for idx in range(self.blank):
            piece = self.sp.id_to_piece(idx)
            letters = [c for c in piece if unicodedata.category(c)[0] in ("L", "M")]
            if not letters or self.sp.is_control(idx) or self.sp.is_unknown(idx) or self.sp.is_byte(idx):
                self.scripts.append(None)
            else:
                self.scripts.append(next((lang for lang in ("hi", "bn") if token_in_language(piece, lang)), "other"))
        self.allowed = {}
        for lang in ("hi", "bn"):
            ids = [idx for idx in range(self.blank)
                   if not (self.sp.is_control(idx) or self.sp.is_unknown(idx) or self.sp.is_byte(idx))
                   and token_in_language(self.sp.id_to_piece(idx), lang)]
            self.allowed[lang] = np.array([*ids, self.blank])
        self.encoder = ort.InferenceSession(str(root / "encoder-sravaani.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(root / "ctc-sravaani.onnx"), options,
                                        providers=["CPUExecutionProvider"])

    def emissions(self, pcm):
        import librosa

        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        if not audio.size:
            return np.empty((0, self.blank + 1), dtype=np.float32)
        if audio.size < 512:
            audio = np.pad(audio, (0, 512 - audio.size))
        mel = librosa.feature.melspectrogram(y=audio, sr=RATE, n_fft=512, win_length=400,
                                             hop_length=160, n_mels=128, center=False,
                                             window="hann", power=2.0)
        logmel = np.log(mel + 2**-24).astype("float32")
        features = (logmel - logmel.mean(axis=1, keepdims=True)) / (logmel.std(axis=1, keepdims=True) + 1e-5)
        encoded, length = self.encoder.run(None, {"audio_signal": features[None],
                                                 "length": np.array([features.shape[1]], dtype=np.int64)})
        scores = self.ctc.run(None, {self.ctc.get_inputs()[0].name: encoded})[0][0, :int(length[0])]
        if scores.shape[-1] != self.blank + 1:
            raise ValueError("Tokenizer size does not match the CTC vocabulary")
        return scores

    def transcribe(self, pcm, language):
        scores = self.emissions(pcm)
        allowed = self.allowed[language]
        prediction = allowed[np.argmax(scores[:, allowed], axis=1)]
        collapsed = [int(idx) for i, idx in enumerate(prediction)
                     if idx != self.blank and (i == 0 or idx != prediction[i-1])]
        return self.sp.decode(collapsed)


class SraVaaniLanguageID:
    """Vote on the unmasked CTC emissions of a short rolling speech window."""
    def __init__(self, model):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self.model = model
        self.vad = get_speech_timestamps
        self.options = VadOptions(min_speech_duration_ms=64, min_silence_duration_ms=128, speech_pad_ms=0)

    def __call__(self, pcm, fresh_frames):
        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        regions = self.vad(audio, self.options)
        fresh_start = len(audio) - fresh_frames
        recent = sum(max(0, part["end"] - max(fresh_start, part["start"])) for part in regions)
        if not recent:
            return Observation(False)
        if recent < RATE // 4:
            return Observation(True)
        votes = {"hi": 0, "bn": 0, "other": 0}
        ids = self.model.emissions(pcm).argmax(axis=1)
        for i, idx in enumerate(ids):
            if idx == self.model.blank or (i and ids[i-1] == idx):
                continue
            script = self.model.scripts[idx]
            if script:
                votes[script] += 1
        total = sum(votes.values())
        if total < 3:
            return Observation(True)
        first, second, _ = sorted(votes, key=votes.get, reverse=True)
        return Observation(True, first, votes[first] / total, (votes[first] - votes[second]) / total)
