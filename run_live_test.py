"""Launch the local microphone test without requiring private replay recordings."""
import argparse
import os
from pathlib import Path
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def build_page(destination, port, *, lab=False, endpoint=False, integrated=False, preservation=False):
    here = ROOT / "playback"
    # The replay view is disabled in this microphone-only build.
    helpers = """
const el=id=>document.getElementById(id);
const audio=el("audio");
const names={bn:"Bengali",hi:"Hindi",en:"English"};
const fmt=seconds=>seconds.toFixed(3);
function node(tag,content,className){const e=document.createElement(tag);
if(content!==undefined)e.textContent=content;if(className)e.className=className;return e}
function drawWave(){}
el("replayMode").disabled=true;
el("replayMode").title="Saved recordings are not included in this microphone test.";
"""
    text = (here / "template.html").read_text("utf8")
    if lab:
        text = text.replace("<body>", '<body data-lab>')
        text = text.replace("</style>", (here/"lab.css").read_text("utf8") + "</style>")
    if endpoint:
        helpers += (here / "endpoint_ui.js").read_text("utf8")
        text = text.replace("</style>", (here/"endpoint.css").read_text("utf8") + "</style>")
    if integrated:
        helpers += (here/"integrated_ui.js").read_text("utf8")
    if preservation:
        helpers += (here/"preservation_ui.js").read_text("utf8")
    for token, value in {
        "__PLAYER_STYLES__": (here / "player.css").read_text("utf8"),
        "__PLAYER_SCRIPT__": helpers,
        "__DIALOGUE_SCRIPT__": "" if lab else (here / "dialogue.js").read_text("utf8"),
        "__MIC_SCRIPT__": (here / ("lab.js" if lab else "mic.js")).read_text("utf8"),
        "__RECORDINGS__": "[]",
    }.items():
        assert text.count(token) == 1
        text = text.replace(token, value)
    text = text.replace("127.0.0.1:17863", f"127.0.0.1:{port}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18249)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--lab", action="store_true", help="Local experimental microphone laboratory")
    parser.add_argument("--endpoint",action="store_true",help="Phase 6B endpoint-only lab")
    parser.add_argument("--integrated",action="store_true",help="Phase 7A local speaker and endpoint lab")
    parser.add_argument("--preservation",action="store_true",help="Phase 7B speaker preservation laboratory")
    args = parser.parse_args()
    if args.preservation:
        args.integrated=True
    if args.integrated:
        args.endpoint=True
    if args.endpoint:
        args.lab=True
    if args.lab:
        os.environ.update(HF_HUB_OFFLINE="1", SRAVAANI_SMART_TURN="on")
    os.environ.update(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION="trained",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off")
    if args.endpoint:
        os.environ.update(SRAVAANI_EN_FINAL="off", SRAVAANI_VERIFY_ENGLISH="0",
                          SRAVAANI_REQUIRE_CALLER_MATCH="off", SRAVAANI_CALLER_FUSION="off")
    from playback import live_server as ls
    from playback.turn_routing import TurnModel
    from playback.speech_check import SpeechChecks
    from voicebot_worker import warm_final_models
    filename = "player.html" if args.port == 18249 else f"player-{args.port}.html"
    ls.PLAYER = ROOT / ".local-demo/live-test" / filename
    Server, Handler, Engine = ls.Server, ls.Handler, ls.Engine
    if args.lab:
        from playback.live_lab import LabServer, LabHandler, LabEngine
        Server, Handler, Engine = LabServer, LabHandler, LabEngine
        ls.PLAYER = ls.PLAYER.with_name(f"lab-{args.port}.html")
    build_page(ls.PLAYER, args.port, lab=args.lab, endpoint=args.endpoint, integrated=args.integrated,
               preservation=args.preservation)
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.authority = f"127.0.0.1:{args.port}"
        server.engine = Engine()
        server.engine.endpoint_only = args.endpoint
        server.engine.integrated_only = args.integrated
        server.engine.preservation_only = args.preservation
        server.engine.model = TurnModel()
        server.engine.speech_checks = SpeechChecks(ROOT / "models/speech-selection")
        if not args.lab:
            server.engine.speech_checks.load_models()
        warm_final_models()
        url = f"http://{server.authority}/#microphone"
        print("Ready " + url, flush=True)
        if args.open:
            threading.Timer(.3, lambda: webbrowser.open(url)).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
