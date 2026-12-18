"""CPU inference with the official SraVaani 1.0 ONNX encoder and CTC head."""
from pathlib import Path
from functools import lru_cache
import json
import unicodedata

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

from detector import Observation, RATE, LANGUAGES


@lru_cache(maxsize=1)
def _mel_basis():
    import librosa
    matrix = librosa.filters.mel(sr=RATE, n_fft=512, n_mels=128)
    matrix.flags.writeable = False
    return matrix


def speech_mel(audio):
    """Reuse only fixed filter coefficients across crops and caller sessions."""
    import librosa
    spectrum = librosa.stft(audio, n_fft=512, win_length=400, hop_length=160,
                            center=False, window="hann")
    return np.einsum("...ft,mf->...mt", np.abs(spectrum) ** 2, _mel_basis(), optimize=True)


def streaming_encoder(source):
    """Use the prepared graph only for the base encoder it was built from."""
    dest = source.parent / "stream-int8"
    try:
        if json.loads((dest / "source.json").read_text()) == encoder_identity(source):
            if (dest / "encoder.onnx").is_file() and (dest / "encoder.onnx.data").is_file():
                return dest / "encoder.onnx"
    except (OSError, ValueError):
        pass
    return source


def encoder_identity(source):
    stat = source.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def token_in_language(piece, language):
    if language == "en":
        return all(unicodedata.category(c)[0] not in ("L", "M")
                   or "LATIN" in unicodedata.name(c, "") for c in unicodedata.normalize("NFC", piece))
    low, high = {"hi": (0x0900, 0x097F), "bn": (0x0980, 0x09FF)}[language]
    for char in piece:
        if unicodedata.category(char)[0] in ("L", "M") and not low <= ord(char) <= high:
            return False
    return True


class SraVaani:
    word_spotter = None

    def __init__(self, model_dir, threads=4, *, streaming=False):
        root = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        encoder = root / "encoder-sravaani.onnx"
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        if streaming:
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            original = encoder
            encoder = streaming_encoder(original)
            options.graph_optimization_level = (ort.GraphOptimizationLevel.ORT_ENABLE_BASIC if encoder == original
                                                else ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED)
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
                self.scripts.append(next((lang for lang in LANGUAGES if token_in_language(piece, lang)), "other"))
        self.allowed = {}
        for lang in LANGUAGES:
            ids = [idx for idx in range(self.blank)
                   if not (self.sp.is_control(idx) or self.sp.is_unknown(idx) or self.sp.is_byte(idx))
                   and token_in_language(self.sp.id_to_piece(idx), lang)]
            self.allowed[lang] = np.array([*ids, self.blank])
        self.encoder = ort.InferenceSession(str(encoder), options,
                                            providers=["CPUExecutionProvider"])
        self.ctc = ort.InferenceSession(str(root / "ctc-sravaani.onnx"), options,
                                        providers=["CPUExecutionProvider"])

    def emissions(self, pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        if not audio.size:
            return np.empty((0, self.blank + 1), dtype=np.float32)
        if audio.size < 512:
            audio = np.pad(audio, (0, 512 - audio.size))
        mel = speech_mel(audio)
        logmel = np.log(mel + 2**-24).astype("float32")
        features = (logmel - logmel.mean(axis=1, keepdims=True)) / (logmel.std(axis=1, keepdims=True) + 1e-5)
        encoded, length = self.encoder.run(None, {"audio_signal": features[None],
                                                 "length": np.array([features.shape[1]], dtype=np.int64)})
        scores = self.ctc.run(None, {self.ctc.get_inputs()[0].name: encoded})[0][0, :int(length[0])]
        if scores.shape[-1] != self.blank + 1:
            raise ValueError("Tokenizer size does not match the CTC vocabulary")
        return scores

    def timed_pieces(self, pcm, language, *, tail_context=b"", scores=None):
        """Collapse repeats and estimate the center sample of each token's first CTC frame."""
        if scores is None:
            scores = self.emissions(pcm)
        if not len(scores):
            return []
        allowed = self.allowed[language]
        prediction = allowed[np.argmax(scores[:, allowed], axis=1)]
        if tail_context:
            # Two decodes of the same speech with different amounts of trailing
            # silence can disagree on the first vowel. The identical left edge
            # gives both CTC outputs the same frame grid. Combine log posteriors
            # only before the second word, leaving later words undisturbed.
            starts = [i for i, idx in enumerate(prediction)
                      if idx != self.blank and (not i or idx != prediction[i-1])
                      and self.sp.id_to_piece(int(idx)).startswith("▁")]
            if len(starts) >= 2:
                limit = starts[1]
                extended = self.emissions(pcm + tail_context)
                joint = scores[:limit, allowed] + extended[:limit, allowed]
                prediction[:limit] = allowed[np.argmax(joint, axis=1)]
        frames = np.flatnonzero((prediction != self.blank) & np.r_[True, prediction[1:] != prediction[:-1]])
        samples = len(pcm) // 2
        return [((2*int(i)+1)*samples//(2*len(scores)), int(prediction[i])) for i in frames]

    def transcribe(self, pcm, language, *, lead_in=b"", tail_context=b""):
        scores = None
        if self.word_spotter is not None:
            scores = self.emissions(pcm)
            matched = self.word_spotter.decode_match(scores, self.allowed[language])
            if matched is not None:
                return matched
        pieces = self.timed_pieces(pcm, language, tail_context=tail_context, scores=scores)
        ids = [token for _, token in pieces]
        if lead_in and pieces and pieces[0][0] >= RATE // 2:
            # An isolated decode may drop speech at its left edge. Use context
            # only to fill the initial blank interval, leaving the rest intact.
            offset = len(lead_in) // 2
            stop = offset + pieces[0][0] - RATE // 5
            contextual = self.timed_pieces(lead_in + pcm, language)
            starts = [i for i, (_, token) in enumerate(contextual) if self.sp.id_to_piece(token).startswith("▁")]
            prefix = []
            for left, right in zip(starts, starts[1:] + [len(contextual)]):
                if offset <= contextual[left][0] and contextual[right-1][0] < stop:
                    prefix.extend(token for _, token in contextual[left:right])
            ids = prefix + ids
        return self.sp.decode(ids)


class SraVaaniLanguageID:
    """Vote on the unmasked CTC emissions of a short rolling speech window."""
    def __init__(self, model):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self.model = model
        self.vad = get_speech_timestamps
        self.options = VadOptions(min_speech_duration_ms=64, min_silence_duration_ms=128, speech_pad_ms=0)

    def speech_regions(self, pcm):
        audio = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        return self.vad(audio, self.options)

    def local_vote(self, pcm):
        """Classify a complete short excerpt using the same unmasked CTC and VAD."""
        return self(pcm, len(pcm) // 2)

    def supports_phrase(self, pcm, language):
        """Require multiple incoming words in the phrase and agreement at its end."""
        ids = self.model.emissions(pcm).argmax(axis=1)
        pieces = [int(v) for i,v in enumerate(ids) if v != self.model.blank and (not i or v != ids[i-1])]
        incoming = [v for v in pieces if self.model.scripts[v] == language]
        if len(incoming) < 3 or sum(self.model.sp.id_to_piece(v).startswith("▁") for v in incoming) < 2:
            return False
        tail_samples = 2 * RATE
        tail = self.local_vote(pcm[-2 * tail_samples:])
        return tail.language == language and tail.score >= 0.8 and tail.margin >= 0.5

    def __call__(self, pcm, fresh_frames):
        regions = self.speech_regions(pcm)
        fresh_start = len(pcm) // 2 - fresh_frames
        recent = sum(max(0, part["end"] - max(fresh_start, part["start"])) for part in regions)
        if not recent:
            return Observation(False)
        if recent < RATE // 4:
            return Observation(True)
        votes = dict.fromkeys((*LANGUAGES, "other"), 0)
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
        first, second = sorted(votes, key=votes.get, reverse=True)[:2]
        return Observation(True, first, votes[first] / total, (votes[first] - votes[second]) / total)
