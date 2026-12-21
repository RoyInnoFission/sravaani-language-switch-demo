"""Incremental CPU decoding for the microphone player. Times use the capture sample clock."""
from pathlib import Path
import os
import sys

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from acoustic_classifier import (LAB, RATE, ROOT, STEP, WIDTH, SraVaani, boundaries,
                                 decode_path, score_features, transition_cost)
from nemo_ctc_ws import WordSpotter

QUIET = (0.0001 * 32768) ** 2
HOP = 2 * STEP
MAX_CELLS = 30


class LiveModel:
    def __init__(self, probe_path=None, *, threads=4, streaming=False):
        self.asr = SraVaani(ROOT / "models/sravaani_onnx", threads=threads, streaming=streaming)
        if streaming:
            self.asr.allowed["mixed"] = np.unique(np.concatenate(list(self.asr.allowed.values())))
        term_path = os.environ.get("SRAVAANI_CONTEXT_TERMS", ROOT / "assets/context-terms.txt")
        self.asr.word_spotter = WordSpotter.load(term_path, self.asr.sp)
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        self.vad = get_speech_timestamps
        self.vad_options = VadOptions(min_speech_duration_ms=64, min_silence_duration_ms=128, speech_pad_ms=160)
        with np.load(probe_path or ROOT / "assets/probe-hi-bn-en.npz", allow_pickle=False) as probe:
            self.probe = dict(probe)
        self.languages = tuple(self.probe["languages"].tolist()) if "languages" in self.probe else ("hi", "bn")
        coef, bias = self.probe["coef"], self.probe["bias"]
        if coef.ndim == 2 and (coef.shape != (2048, len(self.languages)) or bias.shape != (len(self.languages),)):
            raise ValueError("Classifier shape does not match its language labels")
        if not np.isfinite(coef).all() or not np.isfinite(bias).all():
            raise ValueError("Classifier contains non-finite weights")
        # Keep the switch cost per second consistent with the probe's training grid.
        self.penalty = transition_cost(self.probe) * STEP / HOP
        # Pay frontend initialization costs before the microphone starts.
        self.analyze(np.zeros((1, WIDTH), dtype=np.int16), detect_language=not streaming)

    def speech_regions(self, pcm, *, start=0):
        audio = pcm.astype("float32") / 32768
        # Quiet speech must not be discarded solely by microphone gain. Gain is
        # applied only to VAD; ASR continues to receive the original waveform.
        rms = float(np.sqrt(np.mean(audio**2)))
        audio = np.clip(audio[start:] * min(20.0, .03/max(rms,1e-8)), -1, 1)
        return self.vad(audio, self.vad_options)

    def analyze(self, crops, *, detect_language=True):
        """One encoder pass supplies language evidence and caption tokens for each crop."""
        from sravaani import speech_mel
        mel = speech_mel(crops.astype("float32")/32768)
        logmel = np.log(mel + 2**-24).astype("float32")
        features = (logmel-logmel.mean(axis=-1,keepdims=True))/(logmel.std(axis=-1,keepdims=True)+1e-5)
        lengths = np.full(len(crops),features.shape[-1],dtype=np.int64)
        hidden, sizes = self.asr.encoder.run(None, {"audio_signal":features,"length":lengths})
        emissions = self.asr.ctc.run(None, {self.asr.ctc.get_inputs()[0].name:hidden})[0]
        result = []
        for h, n, post in zip(hidden, sizes, emissions, strict=True):
            frames = post[:int(n)]
            raw = frames.argmax(axis=1)
            if not detect_language:
                allowed = self.asr.allowed["mixed"]
                result.append((0.0, {"mixed": allowed[frames[:, allowed].argmax(axis=1)], "raw_ctc": raw}))
                continue
            h = h[:, :int(n)]
            center = h[:, h.shape[1]//3:(2*h.shape[1]+2)//3]
            vector = np.concatenate((center.mean(axis=1),h.mean(axis=1)))
            odds = score_features(vector,self.probe)
            tokens = {lang: ids[frames[:, ids].argmax(axis=1)] for lang, ids in self.asr.allowed.items()}
            tokens["raw_ctc"] = raw
            result.append((odds,tokens))
        return result


class Stream:
    def __init__(self, model, language):
        if language not in model.languages:
            raise ValueError("Starting language is not supported by this probe")
        self.model = model
        self.language = language
        self.base = 0
        self.pcm = np.empty(0, dtype="<i2")
        self.lead = b""
        self.cells = []
        self.covered = 0
        self.detect_language = True
        self.crop_cache = None

    def cut(self):
        count = len(self.pcm) // HOP
        if count < 2:
            return 0
        cells = self.pcm[:count * HOP].reshape(count, HOP).astype("float32")
        powers = (cells * cells).mean(axis=1)
        quiet = powers < QUIET
        gaps = np.flatnonzero(quiet[:-1] & quiet[1:])
        if len(gaps) and gaps[0] + 2 <= MAX_CELLS:
            return (int(gaps[0]) + 2) * HOP
        if count >= MAX_CELLS:
            # Bound the working set on uninterrupted speech.
            return MAX_CELLS * HOP
        return 0

    def extend(self, pcm, final):
        # Decode only the central, nonoverlapping interval of each overlapping crop.
        # Earlier audio supplies context but never contributes duplicate CTC frames.
        starts = np.arange(len(self.cells)*HOP,len(pcm),HOP,dtype=int)
        ends = np.minimum(starts + HOP,len(pcm))
        centers = (starts+ends)//2
        valid = np.ones(len(starts),bool) if final else centers+WIDTH//2 <= len(pcm)
        slices, jobs = [], []
        pad = WIDTH//2
        prior = np.frombuffer(self.lead,dtype="<i2")[-pad:]
        padded = np.concatenate((np.zeros(pad-len(prior),dtype="<i2"),prior,pcm,np.zeros(pad,dtype="<i2")))
        for left,right,center in zip(starts[valid],ends[valid],centers[valid],strict=True):
            power = float(np.mean(pcm[left:right].astype("float32")**2))
            i = len(self.cells)
            zero = np.zeros(len(self.model.languages)) if self.model.probe["coef"].ndim == 2 else 0.0
            self.cells.append((power,zero,{}))
            if power >= QUIET:
                slices.append(padded[center:center+WIDTH])
                jobs.append((i,left,right,center))
        for at in range(0,len(jobs),4):
            if getattr(self, "trace", None):
                self.trace.crops = [(self.base+max(-len(prior),int(center)-pad),
                                     self.base+min(len(pcm),int(center)+pad))
                                    for _,_,_,center in jobs[at:at+4]]
            predictions = self.crop_predictions(slices[at:at+4])
            for (i,left,right,center),(odds,tokens) in zip(jobs[at:at+4],predictions,strict=True):
                n = len(next(iter(tokens.values())))
                t = center - pad + (np.arange(n)+0.5)*WIDTH/n
                ids = {lang:v[(left<=t)&(t<right)] for lang,v in tokens.items()}
                evidence = np.clip(odds,-5,5) if self.model.probe["coef"].ndim == 1 else np.asarray(odds)
                self.cells[i] = (self.cells[i][0],evidence * (right-left)/HOP,ids)

    def crop_predictions(self, crops):
        def analyze(batch):
            if getattr(self, "trace", None):
                spans = [span for span,crop in zip(self.trace.crops,crops)
                         if any(crop is item for item in batch)]
                return self.trace.call("routing crops", spans, self.model.analyze)(
                    np.stack(batch), detect_language=self.detect_language)
            waveform = np.stack(batch)
            return (self.model.analyze(waveform) if self.detect_language
                    else self.model.analyze(waveform, detect_language=False))

        cache = self.crop_cache
        if cache is None:
            yield from analyze(crops)
            return
        # VAD can revisit a provisional pause many times. Reuse the encoder
        # output only when the entire crop, including its context, is identical.
        keys = [crop.tobytes() for crop in crops]
        cached = [cache.get(key) for key in keys]
        missing = [crop for crop, value in zip(crops, cached, strict=True) if value is None]
        predictions = iter(analyze(missing)) if missing else iter(())
        for key, value in zip(keys, cached, strict=True):
            if value is None:
                value = cache[key] = next(predictions)
            yield value
        for _ in range(len(cache) - 64):
            cache.pop(next(iter(cache)))

    def partial_frames(self, left, right, lang):
        cells = self.cells[left//HOP:(right+HOP-1)//HOP]
        return (np.concatenate([cell[2].get(lang, [self.model.asr.blank]) for cell in cells])
                if cells else np.empty(0, dtype=int))

    def partial_words(self, left, right, lang):
        blank = self.model.asr.blank
        frames = self.partial_frames(left, right, lang)
        if not len(frames):
            return ""
        keep = (frames!=blank) & np.r_[True,frames[1:]!=frames[:-1]]
        return self.model.asr.sp.decode(frames[keep].astype(int).tolist())

    def render(self, pcm, final, refine=False):
        self.extend(pcm,final)
        self.covered = min(len(pcm),len(self.cells)*HOP)
        if not self.cells or self.covered == 0:
            return []
        powers = np.array([v[0] for v in self.cells])
        if powers.max() < QUIET:
            return []
        active = powers >= max(QUIET,0.006*np.quantile(powers,0.85))
        if final:
            regions = self.model.speech_regions(pcm)
            voiced = np.array([any(r["start"] < min((i+1)*HOP,len(pcm)) and r["end"] > i*HOP
                                   for r in regions) for i in range(len(self.cells))])
            active &= voiced
            if not active.any():
                return []
        route = decode_path([v[1] for v in self.cells],active,self.language,self.model.penalty,self.model.languages)
        ends = [(at * (HOP//STEP), old, new) for at, old, new in boundaries(route,self.language,self.model.languages)]
        spans = []
        left = 0
        lang = self.language
        for right, _, next_lang in [*ends, (self.covered, None, None)]:
            part = pcm[left:right]
            if len(part) and np.mean(part.astype("float32") ** 2) >= QUIET:
                if refine or (final and self.model.asr.word_spotter is not None):
                    prior = (self.lead + pcm[:left].tobytes())[-3*RATE:]
                    text = self.model.asr.transcribe(part.tobytes(), lang, lead_in=prior)
                else:
                    text = self.partial_words(left,right,lang)
                spans.append({"start": (self.base + left)/RATE, "end": (self.base + right)/RATE,
                              "language": lang, "text": text})
            left, lang = right, next_lang
        return spans

    def feed(self, data, final=False):
        if len(data) % 2:
            raise ValueError("PCM packet ends inside a 16-bit sample")
        samples = np.frombuffer(data, dtype="<i2")
        self.pcm = np.concatenate((self.pcm, samples))
        committed = []
        with threadpool_limits(limits=1, user_api="blas"):
            while len(self.pcm):
                cut = self.cut() or (len(self.pcm) if final else 0)
                if not cut:
                    break
                part = self.pcm[:cut]
                # During uninterrupted speech keep the streamed CTC wording; only
                # spend a second ASR pass when speech pauses or the user presses Stop.
                spans = self.render(part, True, refine=final or cut < MAX_CELLS * HOP)
                if spans:
                    self.language = spans[-1]["language"]
                committed.extend(spans)
                self.base += cut
                self.lead = (self.lead + part.tobytes())[-3*RATE:]
                self.pcm = self.pcm[cut:]
                self.cells.clear()
            partial = self.render(self.pcm, False)
        return {"committed": committed, "partial": partial, "processed": (self.base + self.covered)/RATE}
