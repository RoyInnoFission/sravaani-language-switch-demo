"""Replay frozen gold cases through the production streaming and JSON paths."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
from uuid import uuid4

import numpy as np
import soundfile as sf

from acquire import ROOT, DATA, sha
sys.path.insert(0, str(ROOT))

SETTINGS = dict(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="trained",
                SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off",
                SRAVAANI_BENGALI_CONSENSUS="off")


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x:
                    x.item() if isinstance(x, np.generic) else x.tolist() if isinstance(x, np.ndarray) else str(x)) + "\n", "utf8")


def freeze():
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    sources = {p: sha(ROOT / p) for p in tracked if (ROOT / p).is_file() and
               Path(p).suffix in (".py", ".js", ".json", ".yaml", ".toml")}
    model_files = {p.relative_to(ROOT).as_posix(): sha(p) for p in (ROOT / "models").rglob("*")
                   if p.is_file() and p.suffix in (".onnx", ".bin", ".npy", ".npz", ".json", ".txt")}
    value = dict(created_utc=datetime.now(timezone.utc).isoformat(), settings=SETTINGS,
                 commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                 platform=platform.platform(), python=sys.version, source_hashes=sources,
                 model_hashes=model_files, inference_code_sha256=sha(Path(__file__)),
                 protocol_sha256=sha(Path(__file__).with_name("PROTOCOL.md")))
    dump(DATA / "runtime-freeze.json", value)
    print("FROZEN", len(sources), "source files and", len(model_files), "model files", flush=True)


def replay(case, mode, model, checks, identity=None, paced=False):
    from playback.asr_events import AsrEvents
    from playback.speech_check import VoiceSession, SpeakerGuard
    from playback.turn_routing import TurnStream
    audio, rate = sf.read(DATA / case["audio"], dtype="int16")
    assert rate == 16000 and audio.ndim == 1
    audio = np.r_[audio, np.zeros(38400, dtype="int16")]
    owner = str(uuid4())
    observer = VoiceSession(owner, checks) if mode == "direct" else None
    guard = SpeakerGuard(checks, identity, during_playback=case.get("kind", "").endswith("playback")) if identity else None
    events = AsrEvents(owner, senior_voice=True, diagnostics=True, speaker_observer=observer)
    stream = TurnStream(model, observer, senior_events=events, speaker_guard=guard, browser_preview=True)
    started = time.perf_counter()
    output = dict(case_id=case["id"], mode=mode, paced=paced, turns=[], rejected_turns=[],
                  previews=[], events=[], reference_ready_before=bool(identity and identity.reference is not None),
                  created_utc=datetime.now(timezone.utc).isoformat())
    event_id = 0
    def collect_events():
        nonlocal event_id
        with events.condition:
            for eid, name, payload in list(events.events):
                if eid > event_id:
                    output["events"].append(dict(id=eid, event=name, payload=payload,
                                                  wall_s=time.perf_counter() - started))
                    event_id = eid
    processing = 0.
    preview_previous = None
    chunks = range(0, len(audio), 2560)
    try:
        for offset in chunks:
            end = min(len(audio), offset + 2560)
            if paced:
                wait = started + end / rate - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            began = time.perf_counter()
            final = end == len(audio)
            data = audio[offset:end].astype("<i2").tobytes()
            result = stream.feed(data, final=final)
            elapsed = time.perf_counter() - began
            processing += elapsed
            events.publish(result, elapsed * 1000, len(data) / 32)
            now = time.perf_counter() - started
            for name in ("turns", "rejected_turns"):
                for turn in result.get(name, []):
                    output[name].append({**turn, "emitted_wall_s": now, "received_s": end / rate})
            preview = result.get("live_preview")
            if preview and preview != preview_previous:
                output["previews"].append(dict(wall_s=now, received_s=end / rate, value=preview))
                preview_previous = preview
            collect_events()
        events.finish()
        deadline = time.perf_counter() + 3
        while not events.closed and time.perf_counter() < deadline:
            time.sleep(.025)
            collect_events()
        collect_events()
        output.update(processing_s=processing, elapsed_s=time.perf_counter() - started,
                      input_s=len(audio) / rate, source_s=case["seconds"],
                      metadata_pending=len(events.senior_pending),
                      reference_ready_after=bool(identity and identity.reference is not None),
                      isolation_status=guard.isolation_status if guard else "off")
    except Exception:
        output.update(error=traceback.format_exc(), processing_s=processing,
                      elapsed_s=time.perf_counter() - started, input_s=len(audio) / rate)
    finally:
        events.close()
        if observer:
            observer.close()
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("freeze", "direct", "caller", "isolation", "latency", "multilingual"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    os.environ.update(SETTINGS)
    if args.arm == "freeze":
        freeze()
        return
    frozen = json.loads((DATA / "runtime-freeze.json").read_text("utf8"))
    for p, digest in frozen["source_hashes"].items():
        assert sha(ROOT / p) == digest, f"Runtime changed after freeze: {p}"
    assert sha(Path(__file__).with_name("PROTOCOL.md")) == frozen["protocol_sha256"], "Protocol changed"
    manifest = json.loads((DATA / ("cases-slr104.json" if args.arm == "multilingual" else "cases-notsofar.json")).read_text("utf8"))
    from playback.turn_routing import TurnModel
    from playback.speech_check import SpeechChecks, CallerIdentity
    from voicebot_worker import warm_final_models
    print("LOAD MODELS", args.arm, flush=True)
    model = TurnModel()
    checks = SpeechChecks(ROOT / "models/speech-selection")
    checks.load_models()
    warm_final_models()
    print("MODELS READY", flush=True)
    directory = DATA / "results" / args.arm
    directory.mkdir(parents=True, exist_ok=True)
    cases = manifest["cases"]
    if args.arm == "direct":
        cases = [c for c in cases if c["task"] != "caller"]
    elif args.arm in ("caller", "isolation"):
        cases = [c for c in cases if c["task"] == "caller"]
    elif args.arm == "latency":
        cases = [next(c for c in cases if c["task"] == "recognition" and c["group"] == mid)
                 for mid in dict.fromkeys(c["group"] for c in cases if c["task"] == "recognition")]
    if args.limit:
        cases = cases[:args.limit]
    identities = {}
    try:
        for i, case in enumerate(cases):
            path = directory / (case["id"] + ".json")
            # Caller arms must replay the full session to rebuild its identity.
            if path.exists() and args.arm not in ("caller", "isolation"):
                continue
            identity = None
            if args.arm in ("caller", "isolation"):
                key = case["caller_session"]
                if key not in identities:
                    identities[key] = CallerIdentity(isolate_caller=args.arm == "isolation")
                identity = identities[key]
            before = time.perf_counter()
            result = replay(case, "guard" if identity else "direct", model, checks, identity,
                            paced=args.arm in ("caller", "isolation", "latency"))
            result["case_pcm_sha256"] = case["pcm_sha256"]
            dump(path, result)
            print(json.dumps(dict(n=i+1, total=len(cases), id=case["id"], seconds=round(time.perf_counter()-before, 2),
                                  accepted=len(result["turns"]), held=len(result["rejected_turns"]),
                                  error=result.get("error"), reference_ready=result.get("reference_ready_after")),
                             ensure_ascii=False), flush=True)
    finally:
        checks.work.shutdown(wait=True)


if __name__ == "__main__":
    main()
