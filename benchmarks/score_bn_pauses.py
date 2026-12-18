"""Paired Bengali replay scores. Only the 'done' trials use wall-clock pacing."""
import argparse
import json
from pathlib import Path
import unicodedata

import numpy as np
from rapidfuzz.distance import Levenshtein

from bn_pauses import DONE, OPEN, P


def words(text):
    s = unicodedata.normalize("NFC", text.casefold())
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in s).split()


def summary_ms(values):
    times = np.array(values) * 1000
    return {k: round(float(v), 1) for k, v in zip(
        ("median", "p95", "max"), np.percentile(times, [50, 95, 100]))} if len(times) else {}


def load(tag, index):
    items = [json.loads(line) for line in (P / (tag + ".jsonl")).read_text("utf8").splitlines()]
    result = {(r["kind"], r["i"]): r for r in items}
    assert len(result) == len(items)
    for r in items:
        assert r["sha"] == index[r["i"]]["sha"]
        assert r["paced"] == (r["kind"] == "done")
        assert r["gold"] == index[r["i"]]["end"] / 16000
    return result


def measure(items, index, dev):
    out = {}
    for kind in ("done", "open", "natural", "extended", "separate"):
        rows = [r for (k, i), r in items.items() if k == kind and r["dev"] == dev]
        if not rows:
            continue
        m = out[kind] = {"n": len(rows), "pass": 0, "miss_ids": []}
        durations, delays, errors, count = [], [], 0, 0
        if kind == "open":
            m["above_1500ms"] = 0
        if kind == "done":
            m["single_final"] = 0
        for r in rows:
            i, ts = r["i"], r["turns"]
            one = len(ts) == 1 and ts[0]["reason"] == "pause" and bool(ts[0]["text"].strip())
            if kind in ("open", "done"):
                ref = words(index[i]["ref"])
                count += len(ref)
                errors += Levenshtein.distance(ref, words(" ".join(t["text"] for t in ts)))
                if one:
                    durations.append(ts[0]["end"] - r["gold"])
                if kind == "open":
                    m["above_1500ms"] += int(one and durations[-1] > 1.500001)
                    ok = one and durations[-1] > 2.000001
                else:
                    usable = one and durations[-1] >= -.2
                    if usable:
                        delays.append(ts[0]["wall"] - r["gold"])
                        m["single_final"] += 1
                    ok = usable and 0 <= delays[-1] < .999999
            elif kind == "separate":
                ok = (len(ts) == 2 and all(t["reason"] == "pause" and t["text"].strip() for t in ts)
                      and r["gold"] - .2 <= ts[0]["end"] <= r["resume"] < ts[1]["end"])
            else:
                shift = 2 - index[i]["gap"] if kind == "extended" else 0
                ok = (one and ts[0]["speech"] > r["resume"]
                      and ts[0]["end"] >= r["gold"] + shift - .2)
            if ok:
                m["pass"] += 1
            else:
                m["miss_ids"].append(i)
        if count:
            m.update(word_errors=errors, ref_words=count, wer_pct=round(errors * 100 / count, 2),
                     endpoint_ms=summary_ms(durations))
        if delays:
            m.update(delivery_ms=summary_ms(delays))
    return out


def compare(tags, index):
    datasets = [load(tag, index) for tag in tags]
    keys = datasets[0].keys()
    assert all(d.keys() == keys for d in datasets)
    gaps = [i for i, r in enumerate(index) if r["gap"] >= .32]
    expected = {(kind, i) for kind, ids in (
        ("done", DONE), ("open", OPEN), ("natural", gaps), ("extended", gaps),
        ("separate", [i for j, i in enumerate(DONE) if j % 4][::2])) for i in ids}
    assert keys == expected
    for k in keys:
        assert len({(d[k]["dev"], d[k]["resume"]) for d in datasets}) == 1
    return {name: {tag: measure(data, index, dev) for tag, data in zip(tags, datasets)}
            for name, dev in (("comparison", False), ("development", True))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(args.tags, json.loads((P / "index.json").read_text("utf8")))
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text + "\n", "utf8")
    else:
        print(text)
