"""Disjoint Bengali continuation trials and paced latency checks."""
import argparse
import json
import os

import numpy as np

import bn_pauses as bench
from score_bn_pauses import load, measure, words
from rapidfuzz.distance import Levenshtein

PAIRS = [(38,167),(46,370),(49,316),(126,328),(182,361),(210,556),(217,585),(227,378),
         (245,531),(257,730),(272,9),(343,496),(374,375),(384,654),(388,592),(421,584),
         (438,746),(450,538),(475,236),(480,597),(501,238),(522,685),(527,495),(581,698),
         (595,755),(599,607),(642,360),(668,420),(709,481),(800,268)]
ENDS = [15,54,85,97,125,132,153,164,176,186,201,221,240,254,273,290,308,320,347,404]
TALK_ENDS = [12,14,18,20,23,32,38,39,42,44,46,52,56,59,62,65,75,79,91,126]
TALK_PAIRS = [(15,271),(33,339),(40,473),(41,180),(51,695),(54,244),(57,597),(69,114),
              (70,196),(71,637),(81,641),(96,587),(97,215),(106,644),(110,207),(116,456),
              (130,303),(140,74),(148,458),(137,160)]


OUTPUT = bench.P
FOLLOW_PAIRS, FOLLOW_ENDS = PAIRS, ENDS


def select(talk=False):
    global PAIRS, ENDS
    PAIRS, ENDS = (TALK_PAIRS, TALK_ENDS) if talk else (FOLLOW_PAIRS, FOLLOW_ENDS)
    bench.P = OUTPUT / "talk" if talk else OUTPUT
    bench.INDEX = json.loads((bench.P / "index.json").read_text("utf8"))


def cases():
    ids = ENDS + [k for pair in PAIRS for k in pair]
    assert len(set(ids)) == len(ids)
    if PAIRS is not TALK_PAIRS:
        assert not set(ids).intersection(bench.OPEN + bench.DONE)
    assert all(bench.INDEX[i]["gap"] < .32 for i in ids)
    for i in ENDS:
        yield "done", i, False, bench.read(i), None, True
    for i, j in PAIRS:
        a, b = bench.INDEX[i], bench.INDEX[j]
        source, num = a["id"][:-4].rsplit("_", 1)
        assert b["id"] == f"{source}_{int(num)+1}.wav"
        x, y = bench.read(i), bench.read(j)
        resume = a["end"] + 32000
        silence = resume - len(x) - b["start"]
        assert silence > 0
        yield "continuation", i, False, np.r_[x, np.zeros(silence, dtype="int16"), y], resume, False


def run(tag, model, stream_type):
    with (OUTPUT / (tag + ".jsonl")).open("x", encoding="utf8") as f:
        for trial in cases():
            r = bench.replay(model, stream_type, *trial)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()


def score(tag):
    data = load(tag, bench.INDEX)
    result = measure(data, bench.INDEX, False)
    assert set(data) == ({("done", i) for i in ENDS} | {("continuation", i) for i, _ in PAIRS})
    failures, errors, count = [], 0, 0
    both = 0
    for i, j in PAIRS:
        a, b = bench.INDEX[i], bench.INDEX[j]
        row = data["continuation", i]
        assert row["resume"] == (a["end"] + 32000) / 16000
        ts = row["turns"]
        target = row["resume"] + (b["end"] - b["start"]) / 16000
        ref = words(a["ref"] + " " + b["ref"])
        count += len(ref)
        hyp = words(" ".join(t["text"] for t in ts))
        errors += Levenshtein.distance(ref, hyp)
        if not (len(ts) == 1 and ts[0]["reason"] == "pause" and ts[0]["text"].strip()
                and ts[0]["end"] >= target - .2 and ts[0]["end"] > row["resume"]
                and ts[0]["speech"] > row["resume"]):
            failures.append(i)
        else:
            boundary = len(words(a["ref"]))
            aligned = [pos for op, x, y, _, _ in Levenshtein.opcodes(ref, hyp) if op == "equal"
                       for pos in range(x, y)]
            both += int(bool(aligned) and min(aligned) < boundary <= max(aligned))
    result["continuation"] = dict(n=len(PAIRS), kept=len(PAIRS)-len(failures), miss_ids=failures,
                                  kept_with_aligned_word_on_both_sides=both,
                                  word_errors=errors, ref_words=count, wer_pct=round(100*errors/count, 2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", help="New run name or 'score'")
    parser.add_argument("tags", nargs="*", help="Completed run names to compare")
    parser.add_argument("--talk", action="store_true", help="Use the talk-show panel")
    args = parser.parse_args()
    select(args.talk)
    if args.action == "score":
        if not args.tags:
            parser.error("Specify one or more run names to score.")
        print(json.dumps({tag: score(tag) for tag in args.tags}, indent=2))
    else:
        if args.tags:
            parser.error("Supply only one new run name.")
        os.environ.update(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                          SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off")
        from playback.turn_routing import TurnModel, TurnStream
        from voicebot_worker import warm_final_models
        model = TurnModel()
        warm_final_models()
        run(args.action, model, TurnStream)
