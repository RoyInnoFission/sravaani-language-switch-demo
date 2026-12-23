"""Classic SraVaani 1.5 microphone with local 16 kHz input."""

import os, time, threading, webbrowser
import numpy as np
from playback import live_server as ls, direct_caption as dc
from playback.speech_check import SpeechChecks
from run_live_test import build_page
from prepare_tdt15 import ROOT, ensure
from verify_microphone import verify, track_directory


class Draft15(dc.Draft):
    def decode(self, pcm, context=0):
        if len(pcm) < 800 or np.max(np.abs(pcm.astype(np.int32))) < 32:
            return []
        if self.asr.task == "number":
            return []  # Never display an unchecked number draft.
        z = self.asr.reader.encoder(pcm.astype(np.float32) / 32768.0)
        pieces = []
        self.asr.reader.open.decode(z, self.asr.mask, times=pieces)
        words = []
        for t, token in pieces:
            p = sr.TOKENS[token]
            if not words or p.startswith("▁"):
                words.append([min(t * 1280, len(pcm) - 1), ""])
            words[-1][1] += p.replace("▁", " ")
        return [
            dict(start=self.base + i - context, text=w.strip())
            for i, w in words
            if i >= context and w.strip()
        ]


class Handler(ls.Handler):
    def do_POST(self):
        current.task = self.headers.get("X-Task", "speech")
        current.lang = self.headers.get("X-Decoder", "auto")
        return super().do_POST()


current = threading.local()


class Engine(ls.Engine):
    def request(self, action, owner, *a, **kw):
        if action != "start":
            return super().request(action, owner, *a, **kw)
        lang = getattr(current, "lang", "auto")
        if lang not in ("bn", "hi", "en", "auto"):
            raise ls.ClientError(400, "Invalid language")
        task = getattr(current, "task", "speech")
        if task not in ("number", "speech") or (task == "number" and lang == "auto"):
            raise ls.ClientError(400, "Choose a language for numbers")
        with self.lock:
            fresh = self.owner != owner
            r = super().request(action, owner, *a, **kw)
            if fresh:
                self.model.selected = lang
                self.model.task = task
            return r


def page(PORT):
    ls.PLAYER = ROOT / f".local-demo/live-test/stream15-{PORT}.html"
    build_page(ls.PLAYER, PORT)
    html = ls.PLAYER.read_text("utf8")

    def inject(old, new):
        nonlocal html
        assert old in html, old
        html = html.replace(old, new, 1)

    inject("Speech lab", "1.5 · TDT")
    inject(
        '<label for="micReplyType">',
        """<label for="decoder15">SraVaani 1.5 · Live speech</label>
    <select id="decoder15"><option value="auto">Auto · বাংলা / हिन्दी / English</option>
    <option value="bn">বাংলা · Bengali</option><option value="hi">हिन्दी · Hindi</option><option value="en">English</option></select>
    <p class="live-help">Silero VAD + SmartTurn → SraVaani 1.5. Choose language before starting.</p>
    <p class="live-help">16 kHz · local microphone</p>
    <label for="micReplyType">""",
    )
    inject(
        'if (action === "start" && s.retention)',
        """if(action==="start") options.headers["X-Decoder"]=el("decoder15").value;
    if (action === "start" && s.retention)""",
    )
    inject(
        '<label for="micReplyType">',
        """<label for="task15">Recognition</label><select id="task15"><option value="speech">Conversation</option><option value="number">One number · 1–100</option></select><p class="live-help">For numbers choose a language first, speak one number, then pause. Number mode shows confirmed readings after a pause.</p><label for="micReplyType">""",
    )
    inject(
        'if(action==="start") options.headers',
        'if(action==="start") options.headers["X-Task"]=el("task15").value; if(action==="start") options.headers',
    )
    inject(
        "async function begin() {",
        """async function begin() {
        if (el('task15').value==='number' && el('decoder15').value==='auto') {
          message('Select Bengali, Hindi or English before starting number mode.',true);return;
        }""",
    )
    ls.PLAYER.write_text(html.replace("SraVaani 1.0", "SraVaani 1.5"), "utf8")


def launch(PORT, open_browser):
    global sr
    ensure("sravaani15")
    issues = verify(tdt=True)
    if issues:
        raise RuntimeError("\n".join(issues))
    os.environ.update(
        SRAVAANI_CLASSIC_MIC="on",
        SRAVAANI_SEPFORMER="on",
        SRAVAANI_SMART_TURN="on",
        SRAVAANI_CALLER_FOCUS="off",
        SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",
        SRAVAANI_CALLER_ISOLATION="off",
        SRAVAANI_ADAPTIVE_CALLER="on",
        SRAVAANI_TARGET_ONLY="off",
        SRAVAANI_REQUIRE_CALLER_MATCH="on",
        SRAVAANI_CALLER_FUSION="wideband",
        SRAVAANI_SEGMENT_GATE="on",
        SRAVAANI_FIRST_REPLY="on",
        SRAVAANI_ATTRIBUTED_ASR="off",
        SRAVAANI_SORTFORMER_DIR=str(track_directory()),
    )
    from . import speech_router as sr
    from .adapter import Model15

    page(PORT)
    with ls.Server(("127.0.0.1", PORT), Handler) as server:
        server.authority = "127.0.0.1:" + str(PORT)
        e = server.engine = Engine()
        e.lock = threading.RLock()
        e.model_factory = Model15
        e.draft_factory = Draft15
        e.model = Model15()
        e.speech_checks = SpeechChecks(ROOT / "models/speech-selection")
        e.speech_checks.load_models()
        from playback.speaker_tracks import networks
        from playback.separate import separator

        networks()
        separator()
        e.sepformer_ready = True
        e.last_use = time.monotonic()
        url = f"http://{server.authority}/#microphone"
        print("Ready", url, flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()
