"""Pin and verify the two public BanSpeech shards used by bn_pauses.py."""
import argparse
import hashlib
import io
import json
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from bn_pauses import P
from playback.turn_routing import TurnModel
from faster_whisper.vad import get_vad_model

REV = "53eb3b05eeb283e23879cee99308d643928ec79f"
BASE = f"https://huggingface.co/datasets/nahida39/banspeech/resolve/{REV}/data/"
FILES = {
    "celebrity_interview-00000-of-00001-17e2d1c274b2e140.parquet":
        "17fdfc2f13fb70de8afb460749df3e2b7065c18c74b15536524065fbde9b2c37",
    "class_lecture-00000-of-00001-03a7b7defbd57c0c.parquet":
        "eccaacd2e0a74728efce3fd2108df9cb16d4e4043a4c88995d458b7faf77f116",
}
TALK = {"political_talkshow-00000-of-00001-90370e9116ff7de7.parquet":
        "840adbd288457a78aaa97b6fdf74e5831e28b362bfa43e245ee208f21147886a"}


def screen(item, detector, folder=P):
    audio, sr = sf.read(io.BytesIO(item["audio"]["bytes"]), dtype="int16")
    assert sr == 16000 and audio.ndim == 1
    if not 1 <= len(audio) / sr <= 12:
        return None
    regions = detector.speech_regions(np.r_[audio, np.zeros(8000, dtype="int16")])
    if not regions:
        return None
    start, end = regions[0]["start"], regions[-1]["end"]
    gaps = [(a["end"], b["start"]) for a, b in zip(regions, regions[1:])
            if a["end"] - start >= 11200 and end - b["start"] >= 8000]
    key = hashlib.sha256(audio.tobytes()).hexdigest()
    sf.write(folder / (key + ".wav"), audio, sr)
    return dict(sha=key, id=item["file_path"], ref=item["transcription"], duration=len(audio)/sr,
                start=start, end=end, gaps=gaps, gap=max(((b-a)/sr for a, b in gaps), default=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download missing BanSpeech shards")
    parser.add_argument("--talk", action="store_true", help="Use the independent talk-show panel")
    args = parser.parse_args()
    folder = P / "talk" if args.talk else P
    folder.mkdir(parents=True, exist_ok=True)
    # Only the offline voice activity detector is used to define the timing reference.
    detector = TurnModel.__new__(TurnModel)
    detector.turn_vad = get_vad_model()
    rows = []
    for name, digest in (TALK if args.talk else FILES).items():
        path = folder / name
        if not path.exists() and args.download:
            urllib.request.urlretrieve(BASE + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected BanSpeech shard hash for {name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
            for item in batch.to_pylist():
                row = screen(item, detector, folder)
                if row:
                    rows.append(row)
    rows.sort(key=lambda r: r["sha"])
    key = hashlib.sha256("".join(r["sha"] for r in rows).encode()).hexdigest()
    expected = ("98c88ba2917858aa53bb159fd7324a814ad430aa3dae33364533cf87471f3c96" if args.talk
                else "5680e0d958bd2e8db399ce480e2a7fb71de80b54938c5c11c0c61c92c0818bf5")
    if key != expected:
        raise ValueError("Audio selection changed. Do not reuse the numeric labels.")
    (folder / "index.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    print(len(rows), "clips screened and indexed")


if __name__ == "__main__":
    main()
