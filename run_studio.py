"""Local presentation and engineering views. No production routes."""
import os
import threading
from pathlib import Path
from run_live_test import build_page


def main():
    os.environ.update(HF_HUB_OFFLINE="1",OMP_NUM_THREADS="1",SRAVAANI_HI_FINAL="precision",
        SRAVAANI_SMART_TURN="on",SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
        SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off",
        SRAVAANI_ADAPTIVE_CALLER="off",SRAVAANI_TARGET_ONLY="off",SRAVAANI_SEGMENT_GATE="off",
        SRAVAANI_FIRST_REPLY="off",SRAVAANI_CLASSIC_MIC="off",SRAVAANI_CALLER_FOCUS="off",
        SRAVAANI_ATTRIBUTED_ASR="off",
        SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off",
        SRAVAANI_CONTEXT_TERMS="assets/context-terms.txt")
    from playback import live_server as ls
    from playback.live_lab import LabServer,LabHandler
    from playback.studio import Shared,StudioHandler
    from playback.speech_check import SpeechChecks
    from playback.turn_routing import TurnModel
    from playback.bengali_final import prepare

    class Engineering(LabHandler):
        def do_GET(self):
            if self.path!="/api/office-trace":
                return super().do_GET()
            if (not self.valid_host() or self.headers.get("X-Local-Review")!="1"
                    or self.headers.get("Origin") not in (None,"http://"+self.server.authority)):
                return self.send_json(403,{})
            with self.server.engine.lock:
                trace=list(self.server.engine.last_trace)
            self.send_json(200,trace)

    root=Path(__file__).resolve().parent
    ls.PLAYER=root/".local-demo/live-test/engineering.html"
    build_page(ls.PLAYER,18254,lab=True,endpoint=True,integrated=True,preservation=True)
    page=ls.PLAYER.read_text("utf8").replace("<body data-lab>",'<body data-lab><script>window.unified=true</script>')
    page=page.replace(".epLab #labDetails{display:none!important}",".epLab #labDetails[hidden]{display:none!important}")
    ls.PLAYER.write_text(page,"utf8")
    with LabServer(("127.0.0.1",18254),Engineering) as lab, LabServer(("127.0.0.1",18255),StudioHandler) as demo:
        shared=Shared()
        shared.endpoint_only=shared.integrated_only=shared.preservation_only=True
        shared.model=TurnModel()
        shared.speech_checks=SpeechChecks(root/"models/speech-selection")
        prepare()
        for service in (lab,demo):
            service.engine=shared
            service.authority="127.0.0.1:"+str(service.server_port)
        threading.Thread(target=lab.serve_forever,daemon=True).start()
        print("Ready http://127.0.0.1:18255/ and http://127.0.0.1:18254/#microphone",flush=True)
        try:
            demo.serve_forever()
        finally:
            lab.shutdown()


if __name__=="__main__":
    main()
