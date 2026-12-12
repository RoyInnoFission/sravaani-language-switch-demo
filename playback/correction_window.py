"""Local microphone window showing only the decoder's word replacements."""
import json
from urllib.request import urlopen
import webbrowser

from live_server import Engine, Handler, HERE, Server

PORT = 17865
URL = f"http://127.0.0.1:{PORT}/"


class CorrectionEngine(Engine):
    def request(self, *args):
        result = super().request(*args)
        if "committed" not in result:
            return result
        def changes(rows):
            return [{"start": row["start"], "edits": row["edits"]} for row in rows if row.get("edits")]
        return {"committed": changes(result["committed"]), "partial": changes(result["partial"]),
                "turns": [{"id": t["id"]} for t in result["turns"]],
                "processed": result["processed"], "samples_to_endpoint": result["samples_to_endpoint"]}


class CorrectionHandler(Handler):
    def do_GET(self):
        if not self.valid_host():
            return self.send_json(403, {})
        if self.path == "/health":
            return self.send_json(200, {"app": "word-correction-window"})
        if self.path in ("/", "/mic.js"):
            name, mime = ("corrections.html", "text/html") if self.path == "/" else ("mic.js", "text/javascript")
            return self.send_data(200, (HERE / name).read_bytes(), mime + "; charset=utf-8")
        return super().do_GET()


if __name__ == "__main__":
    try:
        server = Server(("127.0.0.1", PORT), CorrectionHandler)
    except OSError:
        with urlopen(URL + "health", timeout=3) as response:
            if json.load(response).get("app") != "word-correction-window":
                raise RuntimeError("The word correction tester port is occupied.")
        webbrowser.open_new(URL)
    else:
        with server:
            server.authority = f"127.0.0.1:{PORT}"
            server.engine = CorrectionEngine()
            webbrowser.open_new(URL)
            server.serve_forever()
