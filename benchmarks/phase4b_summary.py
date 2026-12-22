"""Aggregate the latest local ratings. Never display speech, expected text or scores."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(records):
    latest = {}
    for item in records:
        latest[item["session"], item["turn"]["id"]] = item
    totals = defaultdict(Counter)
    for item in latest.values():
        config = item["config"]
        key = (config["pair"][:8], config["scenario"]+1, config["mode"], config["context"],
               config["noise"], config["speaker"], config["isolate"], config["smart"],
               config["adaptive"], config["language"], config["replay"])
        totals[key].update(["rated", *item["tags"]])
    return totals


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/".local-demo/phase4b/observations.jsonl"
    if not path.exists():
        raise SystemExit("No ratings saved yet.")
    with path.open(encoding="utf8") as f:
        groups = summarize(json.loads(line) for line in f if line.strip())
    print("Subjective counts only. Tags can overlap.")
    print("take scenario preset context noise voice isolate smart adaptive language replay | counts")
    for key, counts in sorted(groups.items()):
        print(*key, "|", dict(counts))
