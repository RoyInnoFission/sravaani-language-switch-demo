"""Classic microphone with optional research-only RE-USE ahead of both ASR paths."""

import os, time, threading, traceback, webbrowser
import numpy as np
from playback import live_server as ls, direct_caption as dc
from playback.speech_check import SpeechChecks
from run_live_test import build_page
from prepare_tdt15 import ROOT, ensure
from verify_microphone import verify, track_directory
from concurrent.futures import ThreadPoolExecutor

USE_REUSE = os.getenv("SRAVAANI_REUSE") == "research"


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


pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="REUSE")


def setup():
    net = rt_cpu.Online()
    audio = rt_cpu.Audio(net)
    audio.push(bytes(2560))
    audio.push(b"", True)
    return net


class Handler(ls.Handler):
    def do_POST(self):
        if self.path == "/api/enhance":
            if (
                not USE_REUSE
                or not self.valid_host()
                or self.headers.get("Origin") != "http://" + self.server.authority
            ):
                return self.send_json(403, {})
            e = self.server.engine
            try:
                size = int(self.headers.get("Content-Length", "-1"))
                offset = int(self.headers.get("X-Offset", "-1"))
                end = self.headers.get("X-End") == "1"
                if size < 0 or size > 5120 or size % 2 or (not size and not end):
                    raise ValueError()
                self.connection.settimeout(5)
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError()
                with e.nvlock:
                    if (
                        not e.owner
                        or e.owner != self.headers.get("X-Stream-Id")
                        or e.audio is None
                        or e.audio.count != offset
                    ):
                        return self.send_json(409, {})
                    try:
                        out = pool.submit(e.audio.push, data, end).result(timeout=12)
                    except Exception:
                        e.audio = None
                        raise
                    if end:
                        e.audio = None
                return self.send_data(200, out, "application/octet-stream")
            except Exception:
                traceback.print_exc()
                return self.send_json(500, {"error": "Enhancement failed"})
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
                with self.nvlock:
                    self.model.selected = lang
                    self.model.task = task
                    if USE_REUSE:
                        self.audio = pool.submit(rt_cpu.Audio, model).result()
            return r


def page(PORT):
    ls.PLAYER = ROOT / f".local-demo/live-test/stream15-{PORT}.html"
    build_page(ls.PLAYER, PORT)
    html = ls.PLAYER.read_text("utf8")

    def inject(old, new):
        nonlocal html
        assert old in html, old
        html = html.replace(old, new, 1)

    inject("Speech lab", "1.5 · NVIDIA Real-time RE-USE")
    inject(
        '<label for="micReplyType">',
        """<label for="decoder15">SraVaani 1.5 · Live speech</label>
    <select id="decoder15"><option value="auto">Auto · বাংলা / हिन्दी / English</option>
    <option value="bn">বাংলা · Bengali</option><option value="hi">हिन्दी · Hindi</option><option value="en">English</option></select>
    <p class="live-help">NVIDIA Real-time RE-USE → Silero VAD + SmartTurn → SraVaani 1.5. CPU telephone mode · 8 kHz sample rate (4 kHz upper frequency). Choose language before starting.</p>
    <p class="live-help" id="nvStatus" role="status">RE-USE ready · 3 layers · 0 extra look-ahead</p>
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
    if not USE_REUSE:
        html = (
            html.replace("1.5 · NVIDIA Real-time RE-USE", "1.5 · TDT")
            .replace("NVIDIA Real-time RE-USE → ", "")
            .replace(
                "CPU telephone mode · 8 kHz sample rate (4 kHz upper frequency). ", ""
            )
            .replace(
                "RE-USE ready · 3 layers · 0 extra look-ahead",
                "16 kHz · local microphone",
            )
        )
        ls.PLAYER.write_text(html.replace("SraVaani 1.0", "SraVaani 1.5"), "utf8")
        return
    inject("noiseSuppression:true", "noiseSuppression:false")
    inject(
        "function take(s,event) {",
        """function take(s,event) {
      if(s!==current || s.nvEnded)return;
      const packet=event.data;
      const offset=packet.end?packet.samples:packet.offset;
      if(offset!==(s.nvIn||0)){abandon(s,'Microphone samples missing. Restart the microphone.',true);return}
      if(packet.end){s.nvEnded=true;clearTimeout(s.drainTimer)}
      else {
        const part=new Int16Array(packet.pcm);
        s.nvIn=offset+part.length;
        (s.nvQueue ||= []).push(part);
        el("micLevel").value=Math.min(1,packet.peak*3);
        if(s.nvIn-s.samples>rate*6 && !s.stopping)stop(s,"CPU falling behind. Finishing captured speech.");
      }
      runEnhancer(s);
    }
    async function runEnhancer(s){
      if(s.nvBusy)return;
      s.nvBusy=true;
      try{
        const q=s.nvQueue ||= [];
        while(current===s && (q.length>=4 || s.nvEnded)){
          const parts=q.splice(0,Math.min(q.length,8));
          const end=!!s.nvEnded && !q.length;
          const data=new Int16Array(parts.reduce((n,a)=>n+a.length,0));
          let at=0;
          for(const p of parts){data.set(p,at);at+=p.length}
          const t=performance.now();
          const r=await fetch('/api/enhance',{method:'POST',headers:{'X-Stream-Id':s.id,
            'X-Offset':String(s.nvSent||0),'X-End':end?'1':'0','Content-Type':'application/octet-stream'},
            body:data.buffer,signal:AbortSignal.timeout(15000)});
          if(!r.ok)throw Error("Enhancement interrupted. Restart the microphone.");
          const pcm=new Int16Array(await r.arrayBuffer());
          if(s!==current)return;
          s.nvSent=(s.nvSent||0)+data.length;
          s.nvTime=(s.nvTime||0)+performance.now()-t;
          if(!end && s.nvSent)s.nvSpeed=s.nvTime*16/s.nvSent;
          for(let i=0;i<pcm.length;i+=320){
            const block=pcm.slice(i,i+320);
            let peak=0;for(const x of block)peak=Math.max(peak,Math.abs(x)/32768);
            takeEnhanced(s,{data:{pcm:block.buffer,offset:s.samples,peak}});
          }
          if(end && s.samples!==(s.nvIn||0))throw Error("Enhanced sample count mismatch");
          const delay=Math.round(((s.nvIn||0)-s.samples)/16);
          el('nvStatus').textContent='RE-USE · '+(end?'Finished':'Live')+' · '+(s.nvSpeed||0).toFixed(2)+'× processing time / audio duration · '+delay+' ms pending';
          if(end){finishCapture(s);break}
        }
      }catch(e){if(current===s)abandon(s,e.message,true)}
      finally{s.nvBusy=false}
    }
    function takeEnhanced(s,event) {""",
    )
    inject(
        "if (!s.retention) finishCapture(s);",
        "if (!s.retention) take(s,{data:{end:true,samples:s.nvIn||0}});",
    )

    inject(
        'const ready = await request(s,"start");',
        """el("nvStatus").textContent="RE-USE · Starting";
        const ready = await request(s,"start");""",
    )
    ls.PLAYER.write_text(html.replace("SraVaani 1.0", "SraVaani 1.5"), "utf8")


def launch(PORT, open_browser):
    global model, rt_cpu, sr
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

    if USE_REUSE:
        os.environ.setdefault("RT_THREADS", "3")
        from . import rt_cpu

        model = pool.submit(setup).result()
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
        e.nvlock = threading.Lock()
        e.audio = None
        url = f"http://{server.authority}/#microphone"
        print("Ready", url, flush=True)
        if open_browser:
            webbrowser.open(url)
        server.serve_forever()
