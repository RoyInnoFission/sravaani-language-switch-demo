"""Local-only paired telephone replay. Never serialize audio, text, paths or embeddings."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import threading
import time
import wave

import numpy as np
from scipy.signal import resample_poly


def band(n):
    return int(n >= 8000) + int(n >= 16000)


def panel(root):
    # Rank directories only. Inspect file sizes inside selected calls, no corpus scan.
    def rank(p):
        return sha256(("phase01-v1/" + p.name).encode()).digest()

    count = 0
    for folder in sorted((x for x in root.iterdir() if x.is_dir()), key=rank):
        candidates = []
        for p in folder.glob("*.wav"):
            m = re.search(r"clip_(\d+)\.wav$", p.name, re.I)
            if m:
                candidates.append((int(m[1]), p, p.stat().st_size - 44))
        if not candidates:
            continue
        # Approximate 8 kHz PCM bytes for selection only. Verify actual frames below.
        chosen = []
        for target in (3500, 11500, 33000, 7000, 24000):
            if not candidates:
                break
            item = min(candidates, key=lambda t: (abs(t[2]-target), t[0], t[1].name))
            candidates.remove(item)
            chosen.append(item)
        yield count, sorted(chosen)
        count += 1
        if count == 20:
            return
    raise ValueError("Insufficient calls")


def manifest(calls):
    """Ordinal keys for local annotation joins. Never include source paths or caller IDs."""
    for index, files in calls:
        for ordinal, _ in enumerate(files, 1):
            yield dict(split="dev" if index < 10 else "eval", call=index+1, order=ordinal,
                       domain="Malda telephone", rate=8000, language=None, age_group=None,
                       level=None, environment=None, speakers=None, interruption=None,
                       duration_band=None)


def read_clip(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (8000, 1, 2):
            raise ValueError("Expected mono PCM16 at 8 kHz")
        n = f.getnframes()
        if not 0 < n <= 8000 * 30:
            raise ValueError("Invalid duration")
        src = np.frombuffer(f.readframes(n), "<i2")
        if len(src) != n:
            raise ValueError("Incomplete recording")
    x = resample_poly(src.astype(np.float64), 2, 1)
    return np.clip(np.rint(x), -32768, 32767).astype("<i2")


def peak_mb():
    if os.name != "nt":
        import resource, sys
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1048576 if sys.platform == "darwin" else 1024)
    import ctypes as c
    mem = (c.c_size_t * 10)()
    mem[0] = c.sizeof(mem)
    if not c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), mem, c.sizeof(mem)):
        raise OSError("RAM measurement failed")
    return mem[1] / 1048576


def replay(model, checks, identity, x, trace, paced):
    from playback.speech_check import SpeakerGuard
    from playback.turn_routing import TurnStream
    guard = SpeakerGuard(checks, identity)
    stream = TurnStream(model, speaker_guard=guard, browser_preview=True, endpoint_context="faq")
    if trace:
        stream.audit = trace
    started = time.perf_counter()
    counts = Counter()
    delays = []
    work = 0.
    texts = []
    for i in range(0, len(x)+2560, 2560):
        data = x[i:i+2560].tobytes()
        due = started + min(i+2560, len(x))/16000
        if paced:
            time.sleep(max(0, due-time.perf_counter()))
        now = time.perf_counter()
        result = stream.feed(data, final=not data)
        done = time.perf_counter()
        work += done-now
        delays.append(1000*(done-(due if paced else now)))
        counts["packets"] += bool(data)
        for t in result["rejected_turns"]:
            counts[t["speaker"]["status"]] += 1
        for t in result["turns"]:
            texts.append(t["transcript"])
            counts["kept"] += 1
        if not data:
            break
    if stream.input_samples != len(x):
        raise RuntimeError("Input clock mismatch")
    if trace:
        if trace.end != len(x) or trace.recover(0, len(x)) != x.tobytes():
            raise RuntimeError("PCM mismatch")
        counts["exact"] = 1
        counts["vad_samples"] = trace.detected
        counts["ctc_samples"] = trace.forwarded
        counts["weak_hold_samples"] = trace.reasons["weak_evidence"]
    return " ".join(texts), counts, work, delays


def sweep(model, x, totals):
    from playback.turn_routing import turn_speech_regions
    audio = x.astype("float32") / 32768
    audio = np.clip(audio * min(20., .03/max(float(np.sqrt(np.mean(audio**2))), 1e-8)), -1, 1)
    scores = model.turn_vad(np.pad(audio, (0, 512-len(audio)%512)))
    for label, params, padding in [
            ("stock", {}, 0), ("short", dict(minimum=1), 0),
            ("sensitive", dict(onset_threshold=.28, offset_threshold=.12), 0),
            ("strict", dict(onset_threshold=.5, offset_threshold=.22), 0),
            ("long", dict(hangover=8), 0), ("fast", dict(hangover=3), 0),
            ("pad64", {}, 1024), ("pad125", {}, 2000), ("pad240", {}, 3840)]:
        regions = turn_speech_regions(scores, len(x), **params)
        mask = np.zeros(len(x), bool)
        for r in regions:
            mask[max(0,r["start"]-padding):r["end"]+padding] = True
        totals[label+"_clips"] += int(bool(regions))
        totals[label+"_samples"] += int(mask.sum())
        totals[label+"_edges"] += int(mask[0]) + int(mask[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "eval", "both"), default="both")
    parser.add_argument("--paced", action="store_true")
    parser.add_argument("--manifest", action="store_true", help="Emit anonymous selection only")
    args = parser.parse_args()
    if args.manifest:
        for row in manifest(panel(args.root)):
            print(json.dumps(row))
        return
    timer = threading.Timer(895, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    begin = time.perf_counter()
    os.environ.update(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off")
    from playback.turn_routing import TurnModel
    from playback.speech_check import SpeechChecks, CallerIdentity
    from playback.retention import Ledger
    from voicebot_worker import warm_final_models
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    checks.load_models()
    warm_final_models()
    calls = list(panel(args.root))
    for split, group in (("dev", calls[:10]), ("eval", calls[10:])):
        if args.split not in ("both", split):
            continue
        totals = Counter()
        stats = {k: Counter() for k in "ABCD"}
        timing = {k: [] for k in stats}
        for index, files in group:
            identities = {k: CallerIdentity(isolate_caller=False) for k in "CD"}
            totals["calls"] += 1
            for _, path, _ in files:
                x = read_clip(path)
                n = len(x)
                totals["samples"] += n
                totals["clips"] += 1
                totals["band"+str(band(n))] += 1
                totals["under300"] += int(n < 4800)
                if split == "dev":
                    sweep(model, x, totals)
                outputs = {}
                for mode in ("ABCD" if totals["clips"] % 2 else "BADC"):
                    cpu = time.process_time()
                    start = time.perf_counter()
                    s = stats[mode]
                    if mode in "AB":
                        spans = [(0, n)] if mode == "A" else [
                            (r["start"], r["end"]) for r in model.speech_regions(x)]
                        text = " ".join(model.asr.transcribe(x[a:b].tobytes(), "mixed") for a,b in spans)
                        s["ctc_samples"] += sum(b-a for a,b in spans)
                        s["empty_regions"] += int(not spans)
                        s["onset_gap"] += int(bool(spans) and spans[0][0] > 0)
                        s["end_gap"] += int(bool(spans) and spans[-1][1] < n)
                        work = time.perf_counter()-start
                        delays = [work*1000]
                    else:
                        text, counts, work, delays = replay(model, checks, identities[mode], x,
                                                           Ledger() if mode == "D" else None, args.paced)
                        s.update(counts)
                    s["cpu"] += time.process_time()-cpu
                    s["wall"] += time.perf_counter()-start
                    s["work"] += work
                    s["nonempty"] += int(bool(text.strip()))
                    s["short_nonempty"] += int(n < 8000 and bool(text.strip()))
                    timing[mode].append(delays[-1])
                    outputs[mode] = text
                totals["cd_equal"] += int(outputs["C"] == outputs["D"])
            print(split, totals["calls"], totals["clips"], round(time.perf_counter()-begin), flush=True)
        for mode,s in stats.items():
            s["rtf"] = s["work"]*16000/totals["samples"]
            s["cpu_pct"] = 100*s["cpu"]/s["wall"]
            s["p50_ms"], s["p95_ms"] = np.percentile(timing[mode], [50,95]).tolist()
        print(json.dumps(dict(split=split, totals=totals, stats=stats, peak_mb=peak_mb(),
                              elapsed=time.perf_counter()-begin)), flush=True)
    timer.cancel()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"Replay stopped ({type(error).__name__}). Check local inputs and models.") from None
