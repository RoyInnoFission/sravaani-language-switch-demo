"""Offline CPU comparison using public NOTSOFAR clips. Never prints transcripts."""
from collections import defaultdict
from copy import copy
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import soundfile as sf

from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.target_speaker import enroll, target_guard
from playback.turn_routing import TurnModel


def words(s):
    return re.findall(r"[\w']+", re.sub("<[^>]+>", "", s.lower()))


def errors(a, b):
    row = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1]+1, prev[j]+1, prev[j-1]+(x != y)))
    return row[-1]


def read(path):
    x, rate = sf.read(path, dtype="int16")
    assert rate == 16000 and x.ndim == 1
    return x


def main():
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_SEGMENT_GATE="on", SRAVAANI_FIRST_REPLY="off", SRAVAANI_ATTRIBUTED_ASR="off")
    root = Path(".local-demo/gold-eval-2026-12-18")
    cases = json.loads((root/"cases-notsofar.json").read_text("utf8"))["cases"]
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api="blas")
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    results = defaultdict(list)

    def run(key, x, profile, ref=None, arm="E"):
        start = perf_counter()
        if arm == "D":
            stream = copy(profile.template)
            y = np.concatenate((stream.push(x.astype(np.float32)/32768), stream.flush()))
            x = np.clip(y*32768, -32768, 32767).astype("<i2")
        if arm in ("B", "E"):
            if arm == "B":
                identity = CallerIdentity(isolate_caller=False)
                identity.reference, identity.confirmation = profile.anchors[:2]
                identity.anchor_lengths = (24000, 24000)
                gate = SpeakerGuard(checks, identity, require_match=True).gate
            else:
                gate = target_guard(checks).gate
                gate.bind(profile)
            chunks = []
            for offset in range(0, len(x), 2560):
                chunks.append(gate.feed(x[offset:offset+2560].tobytes(), model.speech_regions, 1, False))
                if arm == "B" and gate.pending and gate.pending[0]:
                    # Give the previous asynchronous filter its normal processing
                    # opportunity, even when replay runs faster than real time.
                    gate.pending[0].result(timeout=5)
            chunks.append(gate.feed(b"", model.speech_regions, 1, True))
            x = np.frombuffer(b"".join(chunks), "<i2")
        hyp = words(model.asr.transcribe(x.tobytes(), "mixed")) if np.any(x) else []
        gold = words(ref or "")
        results[key].append((int(bool(hyp)), errors(gold, hyp) if gold else 0,
                             len(gold), (perf_counter()-start)*1000))

    def report():
        for key, rows in sorted(results.items()):
            n, err, total, _ = np.sum(rows, axis=0)
            print(key, int(n), "/", len(rows), "WER", round(err/total, 3) if total else "-",
                  "ms", np.percentile(np.array(rows)[:, 3], [50, 95]).round().tolist(), flush=True)

    for session in sorted({c["caller_session"] for c in cases if c.get("kind") == "enroll"}):
        rows = [c for c in cases if c.get("caller_session") == session]
        profile = None
        for c in rows:
            if c["kind"] == "enroll":
                try:
                    candidate = enroll(checks, read(root/c["audio"]).tobytes())
                    profile = profile or candidate
                    print(session, "setup passed")
                except ValueError as exc:
                    print(session, exc)
        if not profile:
            continue
        other = next(read(root/c["audio"]) for c in rows if c["kind"] == "other")
        for c in rows:
            kind = c["kind"]
            if kind not in ("genuine", "brief", "other", "overlap", "noise_only"):
                continue
            x = read(root/c["audio"])
            run("en/"+kind, x, profile)
            if kind not in ("genuine", "brief"):
                continue
            # Known target interval. C removes only the other-only prefix,
            # leaving the same simultaneous speech as B, D and E.
            prefix = min(8000, len(other)//3)
            mixed = np.pad(x.astype(float), (prefix, 0))
            n = min(len(other), prefix+len(x)//2)
            mixed[:n] += other[:n]
            mixed = np.clip(mixed, -32768, 32767).astype("<i2")
            for arm in "ABCDE":
                audio = x if arm == "A" else mixed[prefix:] if arm == "C" else mixed
                run(arm, audio, profile, c["reference"], arm)
        report()
    holdout = Path(".local-demo/multispeaker-holdout")
    references = json.loads((holdout/"references.json").read_text("utf8"))
    labels = {c["clip"]: c["initial"]+("-switch" if c["references"] else "") for c in references}
    files = sorted(holdout.glob("*.wav"), key=lambda p: ("switch" in labels[p.stem], p.name))
    for speaker in sorted({p.stem.split("-")[1] for p in files}):
        clips = [p for p in files if p.stem.split("-")[1] == speaker]
        try:
            profile = enroll(checks, read(clips[0])[:128000].tobytes())
        except ValueError as exc:
            print(speaker, exc)
            continue
        for path in clips[1:]:
            run(labels[path.stem]+"/caller", read(path), profile)
        for path in files:
            if path.stem.split("-")[1] != speaker:
                run(labels[path.stem]+"/other", read(path), profile)
    report()


if __name__ == "__main__":
    main()
