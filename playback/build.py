"""Build a portable offline player from the completed local acoustic experiment."""
import base64
import hashlib
import io
import json
from pathlib import Path
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / ".local-demo" / "acoustic-experiment"
OUTPUT = HERE.parent / "Language switch player.html"
SYSTEMS = {
    "sensitive": ("secondary.json", "secondary-comparison.json", None),
    "current": ("baseline.json", "comparison.json", "baseline"),
    "conservative": ("acoustic.json", "comparison.json", "acoustic"),
}


def read(name):
    return json.loads((LAB / name).read_bytes())


def peaks(pcm, bins=640):
    samples = np.frombuffer(pcm, dtype="<i2").astype(float)
    parts = np.array_split(samples, min(bins, len(samples)))
    envelope = np.array([np.max(np.abs(part)) for part in parts])
    return np.rint(envelope * 255 / max(1, envelope.max())).astype(int).tolist()


def dataset():
    references = read("references.json")
    assert hashlib.sha256((LAB / "references.json").read_bytes()).hexdigest() == (LAB / "references.sha256").read_text().strip()
    systems = {}
    for key, (predictions, score_file, section) in SYSTEMS.items():
        pred = {Path(r["file"].replace(chr(92), "/")).stem: r for r in read(predictions)["recordings"]}
        score = read(score_file)
        if section:
            score = score[section]
        checks = {r["clip"]: r["checks"] for r in score["recordings"]}
        assert set(pred) == set(checks) == {r["id"] for r in references}
        systems[key] = (pred, checks)

    clips = []
    for ref in references:
        clip_id = ref["id"]
        raw = (LAB / "audio" / (clip_id + ".wav")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
        with wave.open(io.BytesIO(raw)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            duration = wav.getnframes() / wav.getframerate()
            assert abs(duration - ref["seconds"]) < 1e-6
            envelope = peaks(wav.readframes(wav.getnframes()))
        routes = {}
        for key, (predictions, checks) in systems.items():
            prediction = predictions[clip_id]
            assert abs(prediction["duration_s"] - duration) < 1e-6
            events = prediction["events"]
            routes[key] = {
                "spans": [e for e in events if e["type"] == "span"],
                "changes": [e for e in events if e["type"] == "switch"],
                "checks": checks[clip_id],
            }
        clips.append({
            "id": clip_id, "speaker": ref["speaker"], "kind": ref["kind"], "initial": ref["lang"],
            "duration": duration, "source": ref["text"], "quote": ref.get("quote"),
            "references": ref["references"], "models": routes, "peaks": envelope,
            "audio": base64.b64encode(raw).decode("ascii"),
        })
    return clips


def build():
    clips = dataset()
    bundle = json.dumps(clips, separators=(",", ":"), ensure_ascii=False).replace("<", r"\u003c")
    document = (HERE / "template.html").read_text(encoding="utf8")
    for token, value in {
        "__PLAYER_STYLES__": (HERE / "player.css").read_text(encoding="utf8"),
        "__PLAYER_SCRIPT__": (HERE / "player.js").read_text(encoding="utf8"),
        "__DIALOGUE_SCRIPT__": (HERE / "dialogue.js").read_text(encoding="utf8"),
        "__MIC_SCRIPT__": (HERE / "mic.js").read_text(encoding="utf8"),
        "__RECORDINGS__": bundle,
    }.items():
        assert document.count(token) == 1
        document = document.replace(token, value)
    OUTPUT.write_text(document, encoding="utf8")
    print(f"Built {OUTPUT} with {len(clips)} verified recordings.")


if __name__ == "__main__":
    build()
