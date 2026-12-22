"""Fixed cold-start scheduling comparison on the 23 historical misses only."""
import argparse
import json
import os
from pathlib import Path
import threading
import time

from benchmarks.phase2a import (BUDGETS, LOCAL, SpeechChecks, TurnModel, development, identity,
                               load_verifier, read_clip, replay, summarize)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    folder = LOCAL.parent/"phase2a"
    full = json.loads((folder/"summary.json").read_text())
    if len(full["natural"]) != 2 or full["seconds"] >= 720:
        raise ValueError("No time remaining for controlled replay")
    timer = threading.Timer(735-full["seconds"],lambda:os._exit(124))
    timer.daemon = True
    timer.start()
    os.environ.update(SRAVAANI_HI_FINAL="precision",SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on",SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off")
    from voicebot_worker import warm_final_models
    history = json.loads((LOCAL/"diagnostics.json").read_text())
    prior = {r["key"]:e for r in history["rows"] for e in r["C"]["events"]
             if "turn" in e and not e["probes"]}
    if len(prior)!=23 or any(e["before"]=="ready" for e in prior.values()):
        raise ValueError("Expected historical unconfirmed cohort")
    clips = [read_clip(p) for group in development(args.root).values()
             for k,p in group.items() if k in prior]
    if len(clips)!=23:
        raise ValueError("Selection changed")
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    checks.load_models()
    v = load_verifier(checks.directory)
    warm_final_models()
    report = {}
    for budget in (None,*BUDGETS):
        wall,cpu = time.perf_counter(),time.process_time()
        rows = [replay(model,checks,identity(v),budget,x) for x in clips]
        report[str(budget)] = summarize(rows,time.perf_counter()-wall,time.process_time()-cpu)
        report["seconds"] = round(time.perf_counter()-start,2)
        (folder/"missing.tmp").write_text(json.dumps(report,indent=2,allow_nan=False))
        (folder/"missing.tmp").replace(folder/"missing.json")
        print("Checkpoint",budget,report["seconds"],flush=True)
    checks.work.shutdown()
    timer.cancel()


if __name__ == "__main__":
    main()
