"""Local model smoke tests with synthetic silence. Run after provisioning the microphone."""

import uuid
from unittest.mock import patch
from prepare_tdt15 import ensure
import voicebot_worker as worker


def main():
    ensure("sravaani15")
    from . import mic
    from .adapter import Model15

    def check(server):
        e = server.engine
        assert isinstance(e.model, Model15)
        for lang in ("bn", "en", "hi"):
            mic.current.lang = lang
            mic.current.task = "number"
            key = str(uuid.uuid4())
            e.request(
                "start",
                key,
                0,
                b"",
                None,
                guard=True,
                browser_preview=True,
                endpoint_context="faq",
            )
            assert e.model.task == "number" and e.model.selected == lang
            audio = bytes(32000)
            if mic.USE_REUSE:
                packets = [
                    mic.pool.submit(e.audio.push, audio[i : i + 2560]).result()
                    for i in range(0, len(audio), 2560)
                ]
                packets.append(mic.pool.submit(e.audio.push, b"", True).result())
                audio = b"".join(packets)
                assert len(audio) == 32000
            e.request("draft-end", key, 0, audio, None, draft_offset=0)
            response = e.request("finish", key, 0, audio, None)
            assert not response["turns"]
            e.request("release", key, 1, b"", None)
            model = Model15()
            assert (
                worker.transcribe(model, bytes(32000), lang, "number")["status"]
                == "no_speech"
            )
            assert not worker.transcribe(model, bytes(32000), lang, "phone")["text"]
            w = worker.WorkerStreams()
            w.adaptive = False
            sid = str(uuid.uuid4())
            w.feed(model, sid, 0, bytes(16000), False)
            result = w.feed(model, sid, 1, b"", True)
            assert not result["text"]
            print(lang, "passed")

    with patch.object(mic.ls.Server, "serve_forever", check):
        mic.launch(0, False)


if __name__ == "__main__":
    main()
