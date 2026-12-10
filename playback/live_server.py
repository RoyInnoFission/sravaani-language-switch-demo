"""Serve the player and its SraVaani microphone endpoint on this laptop."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import time
from urllib.request import urlopen
import webbrowser

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parent))
PLAYER = HERE.parent / "Language switch player.html"
PORT = 17863
APP = "sravaani-microphone-v1"


class ClientError(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.last_use = 0
        self.clear()

    def clear(self):
        self.owner = None
        self.stream = None
        self.sequence = 0
        self.last = None
        self.touched = 0

    def request(self, action, owner, seq, data, lang):
        from playback.turn_routing import TurnModel, TurnStream
        from playback.microphone_stream import MicrophoneStream

        with self.lock:
            self.last_use = time.monotonic()
            if self.owner and time.monotonic() - self.touched > 90:
                self.clear()
            if action == "prepare":
                if self.model is None:
                    self.model = TurnModel(threads=2)
                return {"ready": True}
            if action == "start":
                if lang not in (None, "auto", "hi", "bn", "en"):
                    raise ClientError(400, "Unsupported microphone language.")
                if self.stream and owner != self.owner:
                    raise ClientError(409, "A microphone session is open in another player window.")
                if self.owner != owner:
                    if self.model is None:
                        self.model = TurnModel(threads=2)
                    self.clear()
                    self.stream = TurnStream(self.model) if lang in (None, "auto") else MicrophoneStream(self.model, lang)
                    self.owner = owner
                self.touched = time.monotonic()
                return {"ready": True}
            if not self.owner or self.owner != owner:
                raise ClientError(409, "This session has ended. Start the microphone again.")
            self.touched = time.monotonic()
            if action == "release":
                self.clear()
                return {}
            if self.last and (seq, action) == self.last[:2]:
                return self.last[2]
            if not self.stream or seq != self.sequence:
                raise ClientError(409, "The audio sequence was interrupted. Start a new session.")
            try:
                result = self.stream.feed(data, final=action == "finish")
            except Exception:
                self.clear()
                raise
            self.sequence += 1
            self.last = (seq, action, result)
            if action == "finish":
                self.stream = None
            self.touched = time.monotonic()
            return result


class Server(ThreadingHTTPServer):
    allow_reuse_address = False

    def service_actions(self):
        if self.engine.lock.acquire(blocking=False):
            try:
                if self.engine.owner and time.monotonic() - self.engine.touched > 90:
                    self.engine.clear()
                if self.engine.stream is None and time.monotonic() - self.engine.last_use > 300:
                    self.engine.model = None
            finally:
                self.engine.lock.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, code, body, mime):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "microphone=(self)")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, code, value):
        self.send_data(code, json.dumps(value, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def valid_host(self):
        return self.headers.get("Host") == self.server.authority

    def do_GET(self):
        if not self.valid_host():
            return self.send_json(403, {"error": "Use the local player address."})
        if self.path == "/health":
            return self.send_json(200, {"app": APP})
        if self.path == "/":
            return self.send_data(200, PLAYER.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/mic-worklet.js":
            return self.send_data(200, (HERE / "mic-worklet.js").read_bytes(), "text/javascript; charset=utf-8")
        self.send_json(404, {})

    def do_POST(self):
        if not self.valid_host() or self.headers.get("Origin") != "http://" + self.server.authority:
            return self.send_json(403, {"error": "Open the microphone in the local player."})
        if self.path not in {"/api/prepare", "/api/start", "/api/audio", "/api/finish", "/api/release"}:
            return self.send_json(404, {})
        action = self.path.rsplit("/", 1)[-1]
        try:
            owner = self.headers.get("X-Stream-Id", "")
            if not re.fullmatch(r"[a-f0-9-]{36}", owner):
                raise ClientError(400, "Missing session identifier.")
            size = int(self.headers.get("Content-Length", "-1"))
            seq = int(self.headers.get("X-Sequence", "0"))
            if not 0 <= size <= 128000 or size % 2 or (action != "audio" and size):
                raise ClientError(400, "Invalid audio chunk.")
            self.connection.settimeout(15)
            data = self.rfile.read(size)
            if len(data) != size:
                raise ClientError(400, "Audio chunk was incomplete.")
            result = self.server.engine.request(action, owner, seq, data, self.headers.get("X-Language"))
        except ClientError as error:
            return self.send_json(error.status, {"error": str(error)})
        except (ValueError, TimeoutError):
            return self.send_json(400, {"error": "Invalid or incomplete microphone request."})
        except Exception as error:
            return self.send_json(500, {"error": "Local SraVaani processing failed: " + str(error)})
        self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    authority = f"127.0.0.1:{PORT}"
    url = "http://" + authority + "/"
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        with urlopen(url + "health", timeout=3) as response:
            if json.load(response).get("app") != APP:
                raise RuntimeError("The microphone port is already in use.")
        if args.open:
            webbrowser.open(url + "#microphone")
        return
    with server:
        from build import build
        build()
        server.authority = authority
        server.engine = Engine()
        if args.open:
            threading.Timer(0.3, lambda: webbrowser.open(url + "#microphone")).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
