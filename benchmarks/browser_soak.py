"""Run an isolated Chrome with a public file as its only microphone."""
import argparse
import json
from pathlib import Path
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright
from benchmarks.focus_panel import panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=305)
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    health = json.load(urlopen(url+"/health"))
    assert health["classic"] and not health["focus"] and health["match_language"]
    a, b, c = panel()
    clips = [a[0]]+[b[2], a[1], a[2], c[3], a[6], a[8]]*4
    audio = np.concatenate([np.pad(x, (0,40000)) for x, _ in clips])
    with tempfile.TemporaryDirectory(dir=".local-demo") as temp, sync_playwright() as api:
        wav = Path(temp).resolve()/"public.wav"
        sf.write(wav, audio, 16000)
        browser = api.chromium.launch(channel="chrome", args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            "--use-file-for-fake-audio-capture="+str(wav), "--disable-background-networking"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(type(e).__name__))
        page.goto(url+"/#microphone")
        expected = Path("playback/mic.js").read_text("utf8").replace("127.0.0.1:17863", f"127.0.0.1:{args.port}")
        assert any(expected in text for text in page.locator("script").all_text_contents())
        toggle = page.locator("#micToggle")
        toggle.click()
        page.wait_for_function("document.querySelector('#micButtonText').textContent==='Stop microphone'", timeout=90000)
        start = time.monotonic()
        while (elapsed := time.monotonic()-start) < args.seconds:
            page.wait_for_timeout(min(30000, (args.seconds-elapsed)*1000))
            print(round(time.monotonic()-start, 1), "rows", page.locator("#micTurns article").count(),
                  "clock", page.locator("#micClock").inner_text(), "errors", len(errors), flush=True)
        with page.expect_download(timeout=90000) as download:
            toggle.click()
            page.locator("#focusReport").click(timeout=90000)
        report = json.loads(download.value.path().read_bytes())
        d = report["draft"]
        print("captured", report["recorded_samples"], "draft", d,
              "max recent queue", max(e.get("queued",0) for e in report["progress"]),
              "refs", report["totals"]["references"], "errors", errors)
        assert not errors and d["processed_samples"]==report["recorded_samples"] and not d["missing_samples"]
        assert d["last_word_sample"] > (args.seconds-12)*16000
        browser.close()


if __name__ == "__main__":
    main()
