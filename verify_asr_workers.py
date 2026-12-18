"""Replay PCM16 WAV files in real time through one or more running ASR workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from threading import Barrier
import time
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit
import uuid
import wave


def replay(worker, wav_path, ready):
    address = urlsplit(worker)
    with wave.open(wav_path, "rb") as wav:
        if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (16000, 2, 1):
            raise ValueError("Expected a 16 kHz mono PCM16 WAV")
        pcm = wav.readframes(wav.getnframes()) + bytes(2 * 32000)
    stream = uuid.uuid4()
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=45)
    ready.wait(timeout=30)
    start = time.perf_counter()
    pos = seq = 0
    size = 5120
    endpoints = []
    seen = set()
    first = None
    try:
        while True:
            packet = pcm[pos:pos+size]
            pos += len(packet)
            time.sleep(max(0, start + pos/32000 - time.perf_counter()))
            connection.request("POST", f"/stream?id={stream}&seq={seq}&final={int(not packet)}", packet)
            response = connection.getresponse()
            result = json.loads(response.read())
            elapsed = time.perf_counter() - start
            if response.status != 200:
                raise RuntimeError((response.status, result))
            if result.get("text") and first is None:
                first = elapsed
            for turn in (result.get("endpoint_result") or {}).get("turns", []):
                if turn["id"] not in seen:
                    seen.add(turn["id"])
                    endpoints.append(round(elapsed-turn["last_speech_s"], 3))
            if not packet:
                return dict(worker=worker, audio=wav_path, first_text_s=first,
                            pause_handoff_s=endpoints, text=result["text"])
            size = min(5120, 2*(result.get("samples_to_endpoint") or 2560))
            seq += 1
    finally:
        connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--audio", nargs="+")
    inputs.add_argument("--manifest", type=Path, help="JSON list of audio paths and required_phrases (groups of accepted alternatives)")
    parser.add_argument("--concurrency", type=int, default=1)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("concurrency must be positive")
    cases = ([{"audio": path} for path in args.audio] if args.audio else
             json.loads(args.manifest.read_text(encoding="utf8")))
    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for start in range(0, len(cases), args.concurrency):
            batch = cases[start:start+args.concurrency]
            ready = Barrier(len(batch))
            jobs = []
            for i, case in enumerate(batch, start):
                path = Path(case["audio"])
                if args.manifest:
                    path = args.manifest.parent / path
                jobs.append(pool.submit(replay, args.workers[i % len(args.workers)], str(path), ready))
            for job, case in zip(jobs, batch):
                result = job.result()
                def tokens(text):
                    return "".join(" " if unicodedata.category(c)[0] in "PS" else c
                                   for c in unicodedata.normalize("NFC", text).casefold()).split()
                words = tokens(result["text"])
                def present(phrase):
                    target = tokens(phrase)
                    return bool(target) and any(words[i:i+len(target)] == target for i in range(len(words)))
                result["missing_phrases"] = [group for group in case.get("required_phrases", [])
                                             if not any(present(variant) for variant in group)]
                results.append(result)
    print(json.dumps(results, ensure_ascii=True, indent=2))
    raise SystemExit(int(any(r["missing_phrases"] for r in results)))
