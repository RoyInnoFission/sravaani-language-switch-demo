"""Local PCM worker compatible with voice_agent.phone_recognition's HTTP contract.

Run on the same host as the gateway; set its asr_url to http://127.0.0.1:8104.
The automatic mode returns the mixed transcript and reply language for each turn.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import numpy as np

from detector import LANGUAGES, RATE
from playback.live_decoder import Stream
from playback.turn_routing import TurnModel, TurnStream, span_decision
from uuid import UUID


def final_result(spans, turns, audio_bytes, started):
    route = turns[0] if len(turns) == 1 else span_decision(spans)
    return {"text": " ".join(s["text"] for s in spans), "language": route["language"],
            "turn_route": route, "turns": turns, "spans": spans, "language_mode": "automatic_turn",
            "elapsed_ms": round((time.monotonic()-started)*1000), "audio_ms": audio_bytes/32}


def transcribe(model, pcm, language, field=None):
    if language not in (*model.languages, "auto") or field not in (None, "phone"):
        raise ValueError("Select language=hi, bn or en and optional field=phone")
    if not 3200 <= len(pcm) <= 960000 or len(pcm) % 2:
        raise ValueError("Expected 0.1–30 seconds of mono PCM16 little endian at 16000 Hz")
    started = time.monotonic()
    if language == "auto" and field is None:
        stream = TurnStream(model)
        result = stream.feed(pcm, final=True)
        return {**final_result(result["committed"], result["turns"], len(pcm), started),
                "speech_detected": stream.heard_speech}
    if field == "phone":
        # Preserve the gateway's alternate number-word recognition contract.
        # Unmasked CTC is evidence only; gateway still checks conflicting digits.
        samples = np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        if not model.speech_regions(np.frombuffer(pcm,dtype="<i2")):
            text = ""
        else:
            ids = model.asr.emissions(pcm).argmax(axis=1)
            keep = (ids != model.asr.blank) & np.r_[True, ids[1:] != ids[:-1]]
            text = model.asr.sp.decode(ids[keep].astype(int).tolist())
        spans = []
    else:
        spans = Stream(model, language).feed(pcm, final=True)["committed"]
        text = " ".join(span["text"] for span in spans if span["text"])
    return {"text": text, "language": language, "spans": spans,
            "language_mode": "native_phone_candidate" if field == "phone" else "acoustic_code_switch",
            "elapsed_ms": round((time.monotonic()-started)*1000), "audio_ms": len(pcm)/32}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def log_message(self, *args):
        pass

    def reply(self, status, result):
        body = json.dumps(result, ensure_ascii=False).encode("utf8")
        self.send_response(status)
        if status >= 400:
            # A rejected packet may still have unread body bytes.
            self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def authorized(self):
        # Server-to-server only; never allow a browser origin or DNS rebinding.
        return self.headers.get("Host") == self.server.authority and not self.headers.get("Origin")

    def do_GET(self):
        if not self.authorized():
            return self.reply(403, {"detail": "Local gateway access only"})
        if self.headers.get("Transfer-Encoding") or self.headers.get_all("Content-Length", []) not in ([], ["0"]):
            return self.reply(400, {"detail": "Unexpected request body"})
        if self.path != "/health":
            return self.reply(404, {})
        self.reply(200, {"ready": True, "model": "SraVaani-1.0-ONNX-CTC",
                         "mode": "utterance", "languages": list(self.server.model.languages),
                         "language_mode": "acoustic_code_switch", "automatic_turns": True})

    def do_POST(self):
        if not self.authorized():
            return self.reply(403, {"detail": "Local gateway access only"})
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1:
            return self.reply(400, {"detail": "Expected a single content length"})
        url = urlsplit(self.path)
        if url.path == "/stream":
            return self.stream_packet(url)
        if url.path != "/transcribe":
            return self.reply(404, {})
        try:
            query = parse_qs(url.query, keep_blank_values=True)
            language = query.get("language", [None])[0]
            field = query.get("field", [None])[0]
            size = int(self.headers.get("Content-Length", "0"))
            if size > 960000:
                return self.reply(413, {"detail": "Audio exceeds 30 seconds"})
            if size < 3200 or size % 2 or language not in (*LANGUAGES, "auto") or field not in (None, "phone"):
                raise ValueError("Invalid language, field or PCM body size")
            self.connection.settimeout(15)
            pcm = self.rfile.read(size)
            if len(pcm) != size:
                raise ValueError("Incomplete PCM body")
        except (ValueError, TimeoutError):
            return self.reply(400, {"detail": "Expected language=hi|bn|en and mono PCM16 at 16000 Hz"})
        if not self.server.lock.acquire(timeout=2):
            return self.reply(503, {"detail": "ASR busy"})
        try:
            result = transcribe(self.server.model, pcm, language, field)
        except Exception:
            return self.reply(500, {"detail": "ASR inference failed"})
        finally:
            self.server.lock.release()
        self.reply(200, result)

    def stream_packet(self, url):
        try:
            args = parse_qs(url.query)
            key = str(UUID(args["id"][0]))
            seq = int(args["seq"][0])
            final = args.get("final", ["0"])[0] == "1"
            size = int(self.headers["Content-Length"])
            if seq < 0 or not 0 <= size <= 128000 or size % 2 or (size == 0) != final:
                raise ValueError
            self.connection.settimeout(10)
            pcm = self.rfile.read(size)
            if len(pcm) != size:
                raise ValueError
        except (ValueError, TypeError, KeyError, TimeoutError):
            return self.reply(400, {"detail": "Invalid stream packet"})
        if not self.server.lock.acquire(timeout=5):
            return self.reply(503, {"detail": "ASR busy"})
        try:
            result = self.server.streams.feed(self.server.model, key, seq, pcm, final)
        except ValueError as exc:
            return self.reply(409, {"detail": str(exc)})
        except Exception:
            self.server.streams.sessions.pop(key, None)
            return self.reply(500, {"detail": "Stream inference failed"})
        finally:
            self.server.lock.release()
        self.reply(200, result)


class WorkerStreams:
    def __init__(self):
        self.sessions = {}

    def feed(self, model, key, seq, pcm, final):
        now = time.monotonic()
        for expired in [k for k, v in self.sessions.items() if now-v["touched"] > 90]:
            del self.sessions[expired]
        if key not in self.sessions:
            if len(self.sessions) >= 64:
                finished = [k for k, v in self.sessions.items() if v["stream"] is None]
                if finished:
                    del self.sessions[min(finished, key=lambda k: self.sessions[k]["touched"])]
            if seq or len(self.sessions) >= 64:
                raise ValueError("Stream expired or capacity reached")
            self.sessions[key] = dict(stream=TurnStream(model), next=0, size=0, turns=[], spans=[], ms=0)
        s = self.sessions[key]
        s["touched"] = now
        if seq == s["next"]-1 and final == s["final"]:
            return s["last"]
        if seq != s["next"] or s["stream"] is None or s["size"]+len(pcm) > 960000:
            raise ValueError("Invalid stream sequence or size")
        r = s["stream"].feed(pcm, final)
        s["size"] += len(pcm)
        s["spans"].extend(r["committed"])
        s["turns"].extend(r["turns"])
        s["ms"] += (time.monotonic()-now)*1000
        if final:
            result = final_result(s["spans"], s["turns"], s["size"], now)
            result["speech_detected"] = s["stream"].heard_speech
            result["elapsed_ms"] = round(s["ms"])
            s["stream"] = None
        else:
            result = {"text": " ".join(span["text"] for span in s["spans"]+r["partial"]),
                      "live_route": r["live_route"] or (s["turns"][-1] if s["turns"] else None),
                      "endpointing": "speech_pause", "samples_to_endpoint": r.get("samples_to_endpoint")}
            if s["turns"] and r["live_route"] is None:
                # Everything through this packet has been checked by the ASR.
                # The gateway can close on this boundary even under steady noise.
                result["last_speech_s"] = s["turns"][-1]["last_speech_s"]
                result["endpoint_s"] = s["turns"][-1]["endpoint_s"]
                result["endpoint_result"] = final_result(s["spans"], s["turns"], s["size"], now)
                result["endpoint_result"]["elapsed_ms"] = round(s["ms"])
        s.update(next=seq+1, last=result, final=final)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8104)
    args = parser.parse_args()
    model = TurnModel()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.model = model
        server.lock = threading.Lock()
        server.streams = WorkerStreams()
        server.authority = f"127.0.0.1:{args.port}"
        print("Ready at http://" + server.authority, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
