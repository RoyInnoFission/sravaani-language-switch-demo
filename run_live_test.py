"""Launch the local microphone test without requiring private replay recordings."""
import argparse
import os
import re
from pathlib import Path
import threading
import webbrowser

ROOT = Path(__file__).resolve().parent


def build_page(destination, port, *, lab=False, endpoint=False, integrated=False, preservation=False,
               language_json=False):
    here = ROOT / "playback"
    classic = not lab and os.getenv("SRAVAANI_CLASSIC_MIC") == "on"
    direct = not lab and (classic or os.getenv("SRAVAANI_CALLER_FOCUS") == "on")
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
    if language_json:
        text = text.replace("<body>", '<body class="language-test">')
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
        "__DIALOGUE_SCRIPT__": "" if lab or direct else (here / "dialogue.js").read_text("utf8"),
        "__MIC_SCRIPT__": (here / ("lab.js" if lab else "mic.js")).read_text("utf8"),
        "__RECORDINGS__": "[]",
    }.items():
        assert text.count(token) == 1
        text = text.replace(token, value)
    text = text.replace("127.0.0.1:17863", f"127.0.0.1:{port}")
    if not lab and os.getenv("SRAVAANI_ADAPTIVE_CALLER") == "on":
        text = re.sub(r' *<option value="(?:off|observe|isolate)">[^<]*</option>', '', text)
        text = text.replace('<form id="dialogueForm"', '<form id="dialogueForm" data-first-reply="on" data-adaptive="on"')
        text = text.replace("Paste text to try a reply.", "Only voice-matched microphone replies can be sent.")
        text = text.replace("Say two clear sentences with a pause between them to help the voice filter learn your voice.",
                            "Speak naturally from the first word. Voice learning happens in the background.")
    elif not lab and os.getenv("SRAVAANI_TARGET_ONLY") == "on":
        text = re.sub(r' *<option value="(?:off|observe|isolate)">[^<]*</option>', '', text)
        text = text.replace('<form id="dialogueForm"', '<form id="dialogueForm" data-target-only="on"')
        text = text.replace("Paste text to try a reply.", "Only verified microphone replies can be sent.")
    elif not lab and os.getenv("SRAVAANI_FIRST_REPLY") == "on" and os.getenv("SRAVAANI_SEGMENT_GATE") == "on":
        text = text.replace('<option value="original">Conversation preview',
                            '<option value="original" selected>Conversation preview')
        text = text.replace('<form id="dialogueForm"', '<form id="dialogueForm" data-first-reply="on"')
    if direct:
        text = text.replace('data-adaptive="on"', 'data-adaptive="on" data-focus="on"')
        # Direct start always uses guard. Keep the existing client bindings.
        text = re.sub(r'<label for="micSpeechCheck">.*?</select>\s*<p id="micModeHelp".*?</p>',
                      '<input type="hidden" id="micSpeechCheck" value="guard">'
                      '<span id="micModeHelp" hidden></span>', text, count=1, flags=re.S)
        text = re.sub(r'<details class="panel live-disclosure">\s*<summary><span>Conversation preview</span>.*?</details>',
                      '<form id="dialogueForm" data-adaptive="on" data-focus="on" hidden></form>',
                      text, count=1, flags=re.S)
        if classic:
            text = text.replace('<div id="micTurns"></div>', '<div id="micTurns"></div>'
                                '<details id="alternateDraft" hidden><summary>Other possible voice · unconfirmed, local only</summary>'
                                '<p class="words"></p></details>')
            text = text.replace('data-focus="on"', 'data-focus="on" data-classic="on"')
        else:
            text = text.replace("Words appear as you speak and may change. Finished replies appear below, newest first.",
                                "Live words can include nearby voices. Speaker-checked replies appear separately below.")
            text = text.replace('id="micDraftStatus">Checking who spoke', 'id="micDraftStatus">Unverified · local only')
        text = text.replace('<p id="micFileHelp"',

                            '<button type="button" id="focusReport" hidden>Download filter report</button>'
                            '<p id="micFileHelp"', 1)
    if not lab and os.getenv("SRAVAANI_ATTRIBUTED_ASR") == "on":
        text = text.replace('id="micDraftStatus">Checking who spoke',
                            'id="micDraftStatus">Matching words to the caller')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18249)
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--target-only", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--language-json", action="store_true",
                       help="Show the per-turn language JSON for all voices without calling the LLM.")
    modes.add_argument("--classic-mic", action="store_true",
                       help="Use adaptive first replies with a provisional onset preview.")
    modes.add_argument("--caller-focus", action="store_true",
                        help="Start directly with continuous caller filtering.")
    parser.add_argument("--parallel-ctc", action="store_true",
                        help="Experimentally decode private microphone spans while checking the speaker.")
    parser.add_argument("--checked", action="store_true",
                        help="Require the tested microphone model set and warm the separation stack.")
    parser.add_argument("--lab", action="store_true", help="Local experimental microphone laboratory")
    parser.add_argument("--endpoint",action="store_true",help="Phase 6B endpoint-only lab")
    parser.add_argument("--integrated",action="store_true",help="Phase 7A local speaker and endpoint lab")
    parser.add_argument("--preservation",action="store_true",help="Phase 7B speaker preservation laboratory")
    args = parser.parse_args()
    if args.classic_mic:
        from prepare_tdt15 import use_tdt
        if use_tdt():
            from tdt15.mic import launch
            return launch(args.port,args.open)
    if args.preservation:
        args.integrated=True
    if args.integrated:
        args.endpoint=True
    if args.endpoint:
        args.lab=True
    if args.language_json:
        if args.lab or args.checked or args.parallel_ctc or args.target_only:
            parser.error("Run --language-json separately from the caller verification and laboratory modes.")
        os.environ.update(SRAVAANI_ADAPTIVE_CALLER="off", SRAVAANI_TARGET_ONLY="off",
                          SRAVAANI_FIRST_REPLY="off", SRAVAANI_SEGMENT_GATE="off",
                          SRAVAANI_CLASSIC_MIC="off", SRAVAANI_CALLER_FOCUS="off",
                          SRAVAANI_ATTRIBUTED_ASR="off")
    elif args.lab:
        if args.checked or args.classic_mic or args.caller_focus or args.parallel_ctc or args.target_only:
            parser.error("Laboratory modes run separately from adaptive microphone modes.")
        os.environ.update(HF_HUB_OFFLINE="1", SRAVAANI_SMART_TURN="on",
                          SRAVAANI_ADAPTIVE_CALLER="off", SRAVAANI_TARGET_ONLY="off",
                          SRAVAANI_FIRST_REPLY="off", SRAVAANI_SEGMENT_GATE="off",
                          SRAVAANI_CLASSIC_MIC="off", SRAVAANI_CALLER_FOCUS="off",
                          SRAVAANI_ATTRIBUTED_ASR="off")
    else:
        if (args.caller_focus or args.classic_mic) and (args.target_only or os.getenv("SRAVAANI_TARGET_ONLY") == "on"):
            parser.error("Caller focus requires the adaptive microphone.")
        os.environ["SRAVAANI_CALLER_FOCUS"] = "on" if args.caller_focus else "off"
        os.environ["SRAVAANI_CLASSIC_MIC"] = "on" if args.classic_mic else "off"
        if args.caller_focus or args.classic_mic:
            args.checked = True
        if args.checked:
            if (args.target_only or os.getenv("SRAVAANI_TARGET_ONLY") == "on"
                    or os.getenv("SRAVAANI_SEPFORMER", "on") != "on"):
                parser.error("--checked requires the adaptive microphone and SepFormer")
            from verify_microphone import track_directory, verify
            os.environ["SRAVAANI_SORTFORMER_DIR"] = str(track_directory())
            issues = verify()
            if issues:
                parser.error("\n".join(issues))
        if (ROOT / ".local-demo" / "libri3mix.onnx").is_file():
            os.environ.setdefault("SRAVAANI_SEPFORMER", "on")
        if args.target_only or os.getenv("SRAVAANI_TARGET_ONLY") == "on":
            os.environ.update(SRAVAANI_ADAPTIVE_CALLER="off", SRAVAANI_TARGET_ONLY="on", SRAVAANI_FIRST_REPLY="off",
                              SRAVAANI_ATTRIBUTED_ASR="off", SRAVAANI_SEGMENT_GATE="on")
            from playback.speaker_tracks import networks
            from playback.caller_isolation import warm_isolation
            networks()
            warm_isolation().result()
        else:
            os.environ.update(SRAVAANI_ADAPTIVE_CALLER="on", SRAVAANI_FIRST_REPLY="on",
                              SRAVAANI_SEGMENT_GATE="on",
                              SRAVAANI_ATTRIBUTED_ASR="on" if args.parallel_ctc else "off")
    os.environ.update(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_REQUIRE_CALLER_MATCH="on", SRAVAANI_CALLER_FUSION=(
                          "wideband" if os.getenv("SRAVAANI_SEGMENT_GATE") == "on" else "trained"),
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off")
    if args.language_json:
        # Use the streaming encoder alone so this test can run on a smaller laptop.
        os.environ.update(SRAVAANI_HI_FINAL="off", SRAVAANI_EN_FINAL="off", SRAVAANI_VERIFY_ENGLISH="0",
                          SRAVAANI_BENGALI_PRECISION="0", SRAVAANI_REQUIRE_CALLER_MATCH="off",
                          SRAVAANI_CALLER_FUSION="off", SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="off")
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
               preservation=args.preservation, language_json=args.language_json)
    with Server(("127.0.0.1", args.port), Handler) as server:
        server.authority = f"127.0.0.1:{args.port}"
        server.engine = Engine()
        server.engine.endpoint_only = args.endpoint
        server.engine.integrated_only = args.integrated
        server.engine.preservation_only = args.preservation
        server.engine.model = TurnModel()
        # Do not evict the warmed recognizer on the first idle service tick.
        import time
        server.engine.last_use = time.monotonic()
        server.engine.speech_checks = SpeechChecks(ROOT / "models/speech-selection")
        if not args.lab and not args.language_json:
            server.engine.speech_checks.load_models()
        if not args.language_json:
            warm_final_models()
        if server.engine.adaptive:
            if args.checked:
                from playback.speaker_tracks import networks
                from playback.caller_isolation import warm_isolation
                from playback.final_reading import english_model
                networks()
                warm_isolation().result(timeout=60)
                english_model()
            # Exercise the actual speaker worker before a patient's first word.
            # The synthetic probe has no identity or enrollment side effects.
            import numpy as np
            probe = np.random.default_rng(1).integers(-500, 500, 16000, dtype=np.int16)
            server.engine.speech_checks.inspect_async(probe.tobytes(), enrolling=True).result(timeout=30)
            if os.getenv("SRAVAANI_SEPFORMER") == "on":
                from playback.separate import separator
                separator().split(probe)
                server.engine.sepformer_ready = True
        url = f"http://{server.authority}/" + ("#language-json" if args.language_json else "#microphone")
        print("Ready " + url, flush=True)
        if args.open:
            threading.Timer(.3, lambda: webbrowser.open(url)).start()
        server.serve_forever()


if __name__ == "__main__":
    main()
