"""Three close speakers simulated on a single microphone, using Kathbath fixtures."""
import argparse
import os
from collections import Counter
from pathlib import Path
import numpy as np
from benchmarks.adaptive_replay import clip, replay


def room():
    root = Path(".local-demo/multispeaker-holdout")
    speakers = []
    for i, key in enumerate(("647", "384", "834")):
        rows = []
        for path in sorted(root.glob(f"*-{key}-*.wav")):
            source = np.frombuffer(clip(path), "<i2").astype(float)
            # Equal RMS at one microphone. Slightly different early reflections.
            y = source.copy()
            for delay, gain in ((89+17*i, .18), (253-13*i, .11), (481+9*i, .07)):
                y[delay:] += gain*source[:-delay]
            rows.append(1800*y/np.sqrt(np.mean(y*y)))
        assert len(rows) >= 3, key
        speakers.append(rows)
    return speakers


def mix(*voices):
    length = min(map(len, voices))
    audio = sum(v[:length] for v in voices)
    return np.clip(audio, -32768, 32767).astype("<i2").tobytes()


def session(port):
    a, b, c = room()
    rows = [("caller opens", mix(a[0])), ("caller confirms", mix(a[1])),
            ("left", mix(b[0])), ("right", mix(c[0])), ("both neighbors", mix(b[1], c[1])),
            ("caller returns", mix(a[2])), ("left again", mix(b[2])),
            ("right again", mix(c[2])), ("all three", mix(a[1], b[1], c[1])),
            ("caller last", mix(a[0]))]
    replay(port, rows, dict(packet=[], replay_to_final=[]), gap_ms=int(os.getenv("REPLAY_GAP_MS", "1600")),
           pace_overlap=os.getenv("PACE_OVERLAP") == "1",
           expected=[True, True, False, False, False, True, False, False, None, True])


def audit():
    """Measure extraction quality separately from gate decisions, without ASR."""
    from copy import copy
    from playback.caller_isolation import prepare_reference
    def sisdr(y, x):
        y, x = y.astype(float)-y.mean(), x.astype(float)-x.mean()
        projection = x * (x @ y) / max(1e-10, x @ x)
        return 10*np.log10(max(1e-10, projection @ projection) /
                           max(1e-10, (y-projection) @ (y-projection)))
    speakers = room()
    for index, rows in enumerate(speakers):
        a, b, c = rows[1], speakers[(index+1)%3][1], speakers[(index+2)%3][1]
        ref = np.frombuffer(mix(rows[0][:48000]), "<i2")
        template = prepare_reference([ref])
        for warm in (False, True):
            if warm:
                template.push(ref.astype(np.float32)/32768)
                template.flush()
            for present, sources in [(False, (b, c)), (True, (a, b, c))]:
                x = np.frombuffer(mix(*sources), "<i2").astype(np.float32)/32768
                stream = copy(template)
                y = np.concatenate((stream.push(x), stream.flush()))
                assert len(x) == len(y) and np.isfinite(y).all()
                delta = sisdr(y, a[:len(y)])-sisdr(x, a[:len(y)]) if present else None
                print(index, "warm", warm, "caller", present, "output/input RMS",
                      round(float(np.std(y)/np.std(x)), 3), "SI-SDR change dB",
                      round(delta, 2) if present else "-", flush=True)


def panel():
    from threadpoolctl import threadpool_limits
    from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
    threadpool_limits(limits=1, user_api="blas")
    os.environ.update(SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="wideband",
                      SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_SEGMENT_GATE="on")
    checks = SpeechChecks(Path("models/speech-selection"))
    speakers = room()
    def inspect(*sources):
        return checks.inspect_guard(mix(*sources))
    anchors = [[inspect(x[:24000])[0] for x in rows[:2]] for rows in speakers]
    counts = Counter()
    for i, rows in enumerate(speakers):
        identity = CallerIdentity(isolate_caller=False)
        identity.reference, identity.confirmation = anchors[i]
        identity.anchor_lengths = (24000, 24000)
        gate = SpeakerGuard(checks, identity).gate
        a, b, c = rows[2], speakers[(i+1)%3][2], speakers[(i+2)%3][2]
        for label, sources in [("neighbor", [b]), ("neighbor", [c]), ("pair", [b, c]),
                               ("caller", [a]), ("three", [a, b, c]), ("return", [a])]:
            gate.cursor += 8000
            for offset in range(0, min(map(len, sources))-7999, 16000):
                parts = [x[offset:offset+16000] for x in sources]
                v, overlap, voice, *details = inspect(*parts)
                size = min(map(len, parts))
                ok, reason = gate.evaluate(v, size, gate.clean(overlap, voice, details), voice)
                counts[label, ok] += 1
                if (ok and label in ("neighbor", "pair", "three")) or reason == "competing_voice":
                    print(i, label, offset, reason, round(overlap, 2),
                          [(round(float(x.joint @ v.joint), 2), round(float(x.original @ v.original), 2)) for x in anchors[i]], flush=True)
                gate.cursor += size
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit()
    elif args.port:
        session(args.port)
    else:
        panel()
