"""Isolated local development replay. No server, actions or production configuration edits."""
import argparse
from collections import Counter
from copy import copy, deepcopy
from hashlib import file_digest
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from scipy.signal import butter, sosfilt

from benchmarks.phase01 import peak_mb, read_clip
from benchmarks.phase2b import trial_keys, verify_pins
from benchmarks.phase2b_review import development, reviews

LOCAL = Path(".local-demo/phase4a")
RATE = 16000
BLOCK = 2560
CLOCK = time.perf_counter


def configure():
    os.environ.update(HF_HUB_OFFLINE="1", SRAVAANI_HI_FINAL="precision",
                      SRAVAANI_EN_FINAL="whisper", SRAVAANI_REQUIRE_CALLER_MATCH="on",
                      SRAVAANI_CALLER_FUSION="trained", SRAVAANI_SMART_TURN="on",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off",
                      SRAVAANI_CONTEXT_TERMS="assets/context-terms.txt")


def pins():
    verify_pins()
    for name, digest in json.loads(Path("benchmarks/phase01-models.json").read_text()).items():
        if name.startswith("faster_whisper/") or "/voxlock/" in name:
            continue
        with Path(name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected model asset " + name)


def pcm(x):
    return np.clip(np.rint(x), -32768, 32767).astype("<i2")


class RumbleFilter:
    """Causal low-frequency suppression. Keep filter history only within a clip."""
    def __init__(self):
        self.sos = butter(4, 180, fs=RATE, btype="highpass", output="sos")
        self.state = np.zeros((len(self.sos), 2))

    def apply(self, x):
        y, self.state = sosfilt(self.sos, x, zi=self.state)
        return pcm(y)


def variants(x, other, seed):
    """Deterministic local stressors, never inputs to production."""
    rng = np.random.default_rng(seed)
    t = np.arange(len(x))/RATE
    signal = x.astype(float)
    rms = np.sqrt(np.mean(signal**2))

    def add(noise, snr):
        scale = np.sqrt(np.mean(noise.astype(float)**2))
        if not scale:
            raise ValueError("No background")
        mix = signal + noise*(rms/scale)*10**(-snr/20)
        return pcm(mix/max(1., np.max(np.abs(mix))/31000))

    def low(hz):
        return sosfilt(butter(2, hz, fs=RATE, output="sos"), rng.normal(size=len(x)))

    yield "quiet", pcm(.1*signal)
    yield "fan", add(low(400) + .25*np.sin(2*np.pi*100*t), 5)
    yield "ac", add(low(180) + .2*np.sin(2*np.pi*50*t), 5)
    yield "traffic", add(low(700)*(.2+np.sin(4*t)**2), 5)
    lost = pcm(np.round(signal/256)*256)
    for i in range(3200, len(x), 6400):
        lost[i:i+320] = 0
    yield "channel", lost
    if len(other) < len(x):
        raise ValueError("Competing source too short")
    yield "speech", add(other[:len(x)], 0)
    # Delayed competing voice stands in for playback, no aligned bot reference.
    yield "echo_proxy", add(np.pad(other[:len(x)-1920], (1920, 0)), 6)


def windows(regions, n, pad):
    spans = []
    for r in regions:
        a, b = max(0, r["start"]-pad), min(n, r["end"]+pad)
        if spans and spans[-1][1] >= a:
            spans[-1] = (spans[-1][0], max(b, spans[-1][1]))
        else:
            spans.append((a, b))
    return spans


def batch(model, x, mode):
    if mode == "A":
        spans = [(0, len(x))]
    else:
        spans = windows(model.speech_regions(x), len(x), 2000 if mode == "P" else 0)
    text = " ".join(model.asr.transcribe(x[a:b].tobytes(), "mixed") for a,b in spans).strip()
    gaps = [b-a for (_,a),(b,_) in zip(spans, spans[1:])]
    if spans:
        gaps.append(len(x)-spans[-1][1])
    return dict(provisional=text, start=bool(spans and spans[0][0] == 0),
                end=bool(spans and spans[-1][1] == len(x)),
                samples=sum(b-a for a,b in spans), silence600=sum(g >= 9600 for g in gaps))


def streaming(model, x, mode, checks=None, identity=None, paced=True):
    from playback.turn_routing import TurnStream
    from playback.speech_check import SpeakerGuard
    local = copy(model)
    scores = []
    if mode == "R":
        local.completion_model = None
    else:
        def score(audio):
            value = model.completion_model(audio)
            if value is None:
                raise RuntimeError("Smart Turn failed")
            scores.append(value)
            return value
        local.completion_model = score
    guard = SpeakerGuard(checks, identity) if mode == "E" else None
    stream = TurnStream(local, speaker_guard=guard, browser_preview=True, endpoint_context="faq")
    filt = RumbleFilter() if mode == "D" else None
    words, events, waits = [], Counter(), []
    start = CLOCK()
    work = 0.
    for i in range(0, len(x)+BLOCK, BLOCK):
        chunk = x[i:i+BLOCK]
        due = start + min(i+BLOCK, len(x))/RATE
        if paced:
            time.sleep(max(0, due-CLOCK()))
        t = CLOCK()
        if filt and len(chunk):
            chunk = filt.apply(chunk)
        out = stream.feed(chunk.tobytes(), final=not len(chunk))
        done = CLOCK()
        work += done-t
        for turn in out["turns"]:
            words.append(turn["transcript"])
            events[turn["reason"]] += 1
            if turn["pause_policy"]:
                waits.append(turn["pause_policy"]["wait_ms"])
        for reject in out["rejected_turns"]:
            events[reject["speaker"]["status"]] += 1
        if not len(chunk):
            break
    if stream.input_samples != len(x):
        raise RuntimeError("Sample clock mismatch")
    return dict(provisional=" ".join(words).strip(), events=dict(events), waits=waits,
                smart=len(scores), work=work, delay=(done-due)*1000 if paced else None)


def measure(model, x, mode, checks, identity):
    start = CLOCK()
    cpu = time.process_time()
    if mode in ("A", "B", "P"):
        row = batch(model, x, mode)
        row.update(work=CLOCK()-start, delay=(CLOCK()-start)*1000)
    else:
        row = streaming(model, x, mode, checks, identity, paced=mode != "R")
    row.update(cpu=time.process_time()-cpu, wall=CLOCK()-start)
    return row


def main(root):
    start = CLOCK()
    timer = threading.Timer(850, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    configure()
    from playback.speech_check import CallerIdentity, SpeechChecks
    from playback.turn_routing import TurnModel
    from voicebot_worker import warm_final_models
    pins()
    groups = development(root)
    from benchmarks.phase4a_review import prepare
    labels = reviews(groups)
    patients, controls = trial_keys(groups, labels)
    _, panel = prepare(groups, labels)
    samples = {k:read_clip(groups[i][k]) for i,keys in patients.items() for k in keys}
    if len(samples) > 46 or not controls:
        raise ValueError("Unexpected development panel")
    model = TurnModel()
    if model.completion_model is None:
        raise RuntimeError("Smart Turn unavailable")
    checks = SpeechChecks(Path("models/speech-selection"))
    checks.load_models()
    warm_final_models()
    LOCAL.mkdir(parents=True, exist_ok=True)
    rows = []
    data = dict(rows=rows, clips=len(samples), complete=False, binding=panel["binding"])

    def save():
        data.update(seconds=round(CLOCK()-start, 2), peak=round(peak_mb(), 1))
        pending = LOCAL/"private.tmp"
        pending.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        pending.replace(LOCAL/"private.json")
        print("Checkpoint", len(rows), data["seconds"], flush=True)

    def run(key, kind, x, caller):
        row = dict(key=key, kind=kind, n=len(x))
        modes = "ABPCDR" if kind == "patient" else "ABCD"
        if caller is not None:
            modes += "E"
        for mode in (modes if len(rows)%2 == 0 else modes[::-1]):
            row[mode] = measure(model, x, mode, checks, caller)
        rows.append(row)
        save()

    # Guard context follows chronology. Snapshot only for independent stress trials.
    before = {}
    for keys in patients.values():
        caller = CallerIdentity(isolate_caller=False)
        for k in keys:
            before[k] = deepcopy(caller)
            run(k, "patient", samples[k], caller)
    for a,b,q in controls:
        caller = CallerIdentity(isolate_caller=False)
        for k in sorted([a,b]):
            streaming(model, samples[k], "E", checks, caller)
        run(q, "other", samples[q], caller)
    # Choose up to two targets by duration alone from explicit comparisons.
    pairs = sorted({(k,q) for a,b,q in controls for k in (a,b)
                    if RATE <= len(samples[k]) <= min(len(samples[q]), 4*RATE)},
                   key=lambda pair:(-len(samples[pair[0]]), pair))
    chosen = set()
    for k,q in pairs:
        if k in chosen:
            continue
        chosen.add(k)
        for kind,x in variants(samples[k], samples[q], 400+len(chosen)):
            if CLOCK()-start > 790:
                break
            run(k, kind, x, deepcopy(before[k]))
        if len(chosen) == 2:
            break
    checks.work.shutdown()
    data["complete"] = True
    save()
    timer.cancel()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
