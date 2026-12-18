"""Compare the production streaming endpoint against a fixed public label panel."""
from collections import Counter
from pathlib import Path
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from statistics import median

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks/gold_eval"))
from run import SETTINGS, DATA

OUT = ROOT / ".local-demo/turn-eval"
RATE = 16000


def prepare():
    import pyarrow.parquet as pq
    from scipy.signal import resample_poly
    from math import gcd
    file = OUT / "test.parquet"
    with file.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == "272d19c7374fade945f5b623f341472556b285995c2e2caa4478e0fa05f603eb"
    rows, counts = [], Counter()
    for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
        for item in batch.to_pylist():
            lang, done = item["language"], item["endpoint_bool"]
            if lang not in {"ben", "hin", "eng"} or counts[lang, done] >= 12:
                continue
            if lang == "eng" and item["synthetic"]:
                continue
            x, rate = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="float32", always_2d=True)
            if not 1 <= len(x) / rate <= 7:
                continue
            x = x.mean(axis=1)
            if rate != RATE:
                g = gcd(rate, RATE)
                x = resample_poly(x, RATE // g, rate // g)
            counts[lang, done] += 1
            filename = item["id"] + ".wav"
            sf.write(OUT / filename, x, RATE, subtype="PCM_16")
            rows.append(dict(id=item["id"], language=lang, complete=done, synthetic=item["synthetic"],
                             source=item["dataset"], paced=done and counts[lang, done] <= 2, file=filename))
        if sum(counts.values()) == 72:
            break
    print(counts)
    (OUT / "panel.json").write_text(json.dumps(rows, indent=2), "utf8")


def cases():
    for c in json.loads((DATA / "cases-notsofar.json").read_text("utf8"))["cases"]:
        if c["task"] == "pause":
            yield dict(id=c["id"], file=str(DATA / c["audio"]), resume=c["protected_gaps"][0][1])
    panel = json.loads((OUT / "panel.json").read_text("utf8"))
    yield from panel
    for lang in ("ben", "hin", "eng"):
        done = [c for c in panel if c["language"] == lang and c["complete"]]
        for i, (a, b) in enumerate(zip(done[::2], done[1::2])):
            yield dict(id=f"{lang}-pair-{i}", language=lang, file=a["file"], second=b["file"])


def streams(tag, current):
    """Optionally interleave a verified baseline on exactly the paced clips."""
    old = OUT / "baseline_turn_routing.py"
    reference = None
    if tag != "before" and old.exists():
        if hashlib.sha256(old.read_bytes()).hexdigest() != "820a035d42a18fc3e4de3c4fb58ed43edba06dcf4a3bdb5c887cb70de7af4ce1":
            raise ValueError("Use playback/turn_routing.py from 7f99993 with LF line endings")
        spec = importlib.util.spec_from_file_location("baseline_turn_routing", old)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = module.TurnStream
    flip = False
    for case in cases():
        if reference and case.get("paced"):
            versions = [reference, current] if not flip else [current, reference]
            flip = not flip
            for version in versions:
                yield case, version, version is reference
        else:
            yield case, current, False


def run(tag, *, paced_only=False):
    os.environ.update(SETTINGS)
    from playback.turn_routing import TurnModel, TurnStream
    from voicebot_worker import warm_final_models
    model = TurnModel()
    if tag != "before" and getattr(model, "completion_model", None) is None:
        raise RuntimeError("Install the verified Smart Turn model before the comparison")
    warm_final_models()
    print("ready", flush=True)
    with (OUT / (tag + ".jsonl")).open("x", encoding="utf8") as f:
        for case, stream_type, baseline in streams(tag, TurnStream):
            if paced_only and not case.get("paced"):
                continue
            audio, rate = sf.read(OUT / case["file"], dtype="int16")
            assert rate == RATE and audio.ndim == 1
            if "second" in case:
                case["next_start"] = len(audio)/RATE + 1.3
                audio = np.r_[audio, np.zeros(round(1.3*RATE), dtype="int16"),
                              sf.read(OUT / case["second"], dtype="int16")[0]]
            x = np.r_[audio, np.zeros(4 * RATE, dtype="int16")]
            regions = model.speech_regions(x)
            end = regions[-1]["end"] / RATE if regions else None
            stream = stream_type(model, browser_preview=True)
            start = time.perf_counter()
            turns = []
            for i in range(0, len(x), 2560):
                chunk = x[i:i+2560]
                if case.get("paced"):
                    time.sleep(max(0, start + (i + len(chunk))/RATE - time.perf_counter()))
                result = stream.feed(chunk.tobytes(), final=i + len(chunk) == len(x))
                wall = time.perf_counter() - start
                for t in result["turns"]:
                    turns.append(dict(endpoint=t["endpoint_s"], speech=t["last_speech_s"], reason=t["reason"],
                                      policy=t.get("pause_policy"), wall=round(wall, 4), text=t["transcript"]))
                if turns and i >= len(audio) and not stream.open_turn:
                    break
            row = dict(**case, end=end, length=len(audio)/RATE, turns=turns)
            if baseline:
                with (OUT / (tag + "-paired-baseline.jsonl")).open("a", encoding="utf8") as paired:
                    paired.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(case["id"], case.get("complete"), end, [t["endpoint"] for t in turns], flush=True)


def summary(tag):
    rows = [json.loads(s) for s in (OUT / (tag + ".jsonl")).read_text("utf8").splitlines()]
    assert len(rows) == 99 and {r["id"] for r in rows} == {c["id"] for c in cases()}
    def single(r):
        return len(r["turns"]) == 1 and r["turns"][0]["reason"] == "pause" and r["end"] is not None
    def gap(r):
        return r["turns"][0]["endpoint"] - r["end"]
    def stats(items):
        done = [r for r in items if r.get("complete")]
        open_ = [r for r in items if r.get("complete") is False]
        pairs = [r for r in items if "next_start" in r]
        wall = [r["turns"][0]["wall"]-r["end"] for r in done if r["paced"] and single(r)]
        delays = [gap(r) for r in done if single(r)]
        return dict(unfinished=len(open_),
                    open_at_1500ms=sum(single(r) and gap(r) > 1.50001 for r in open_),
                    open_at_2000ms=sum(single(r) and gap(r) > 2.00001 for r in open_),
                    complete=len(done), ended_by_1200ms=sum(single(r) and -.2 <= gap(r) <= 1.20001 for r in done),
                    ended_by_1850ms=sum(single(r) and -.2 <= gap(r) <= 1.85001 for r in done),
                    endpoint_ms=sorted(round(1000*d) for d in delays),
                    median_endpoint_ms=round(1000*median(delays)) if delays else None,
                    paced_final_ms=[round(1000*w) for w in wall],
                    median_paced_final_ms=round(1000*median(wall)) if wall else None,
                    pairs=len(pairs), separated=sum(len(r["turns"]) == 2 and
                        r["turns"][0]["endpoint"] <= r["next_start"] < r["turns"][1]["endpoint"] and
                        all(t["reason"] == "pause" for t in r["turns"]) for r in pairs))
    paired = OUT / (tag + "-paired-baseline.jsonl")
    matched = {}
    if paired.exists():
        old = [json.loads(s) for s in paired.read_text("utf8").splitlines()]
        assert [r["id"] for r in old] == [r["id"] for r in rows if r.get("paced")]
        matched = {"paired_baseline_ms":stats(old)["paced_final_ms"],
                   "paired_baseline_median_ms":stats(old)["median_paced_final_ms"]}
    return dict(total=len(rows), overall=stats(rows), **matched,
                languages={l:stats([r for r in rows if r.get("language")==l]) for l in ("ben","hin","eng")},
                pauses={r["id"]:single(r) and r["turns"][0]["endpoint"] > r["resume"]
                        for r in rows if "resume" in r})


def latency_comparison(tag):
    def read(name):
        data = (OUT / (name + ".jsonl")).read_text("utf8").splitlines()
        return {r["id"]: r for r in map(json.loads, data) if r.get("paced")}
    old, new = read(tag + "-paired-baseline"), read(tag)
    assert len(old) == 6 and old.keys() == new.keys()
    rows = []
    for key, a in old.items():
        b = new[key]
        assert a["end"] == b["end"] and a["end"] is not None
        first, = a["turns"]
        last, = b["turns"]
        rows.append(dict(id=key, language=a["language"],
                         before_ms=round(1000 * (first["wall"] - a["end"])),
                         after_ms=round(1000 * (last["wall"] - b["end"])),
                         same_final_text=first["text"] == last["text"]))
    return dict(rows=rows, before_median_ms=median(r["before_ms"] for r in rows),
                after_median_ms=median(r["after_ms"] for r in rows))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "score":
        print(json.dumps({tag:summary(tag) for tag in sys.argv[2:]}, indent=2))
    elif sys.argv[1] == "timing":
        print(json.dumps({tag:latency_comparison(tag) for tag in sys.argv[2:]}, indent=2))
    else:
        run(sys.argv[1], paced_only="--paced-only" in sys.argv[2:])
