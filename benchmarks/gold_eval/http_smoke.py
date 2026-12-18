"""One actual HTTP/SSE replay on an isolated server; never reuse the user's session."""
import json
import os
import sys
import threading
import time
from urllib.request import Request,urlopen
from uuid import uuid4

import numpy as np
import soundfile as sf

from acquire import DATA,ROOT
from run import SETTINGS
sys.path.insert(0,str(ROOT))


def main():
    os.environ.update(SETTINGS)
    from playback.live_server import Server,Handler,Engine
    from playback.turn_routing import TurnModel
    from playback.speech_check import SpeechChecks
    from voicebot_worker import warm_final_models
    case=next(c for c in json.loads((DATA/"cases-notsofar.json").read_text("utf8"))["cases"]
              if c["id"]=="MTG_32000-solo-00")
    audio,rate=sf.read(DATA/case["audio"],dtype="int16")
    assert rate==16000
    audio=np.r_[audio,np.zeros(38400,dtype="int16")]
    model=TurnModel()
    checks=SpeechChecks(ROOT/"models/speech-selection")
    checks.load_models()
    warm_final_models()
    responses=[]
    owner=str(uuid4())
    with Server(("127.0.0.1",0),Handler) as server:
        server.authority="127.0.0.1:"+str(server.server_address[1])
        server.engine=Engine()
        server.engine.model=model
        server.engine.speech_checks=checks
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        origin="http://"+server.authority
        def post(action,seq=0,data=b""):
            headers={"Origin":origin,"X-Stream-Id":owner,"X-Sequence":str(seq),"X-Language":"auto",
                     "X-Speech-Check":"observe","X-Live-Preview":"on","X-Speaker-Test":"off",
                     "Content-Type":"application/octet-stream"}
            with urlopen(Request(origin+"/api/"+action,data=data,headers=headers),timeout=60) as response:
                assert response.status==200
                value=json.load(response)
                responses.append(dict(action=action,seq=seq,result=value))
                return value
        try:
            post("start")
            seq=0
            for offset in range(0,len(audio),2560):
                post("audio",seq,audio[offset:offset+2560].astype("<i2").tobytes())
                seq+=1
            post("finish",seq)
            with urlopen(Request(origin+"/api/events?id="+owner,headers={"Origin":origin}),timeout=30) as response:
                sse=response.read().decode("utf8")
            turns=[t for r in responses for t in r["result"].get("turns",[])]
            metadata=[]
            for block in sse.split("\n\n"):
                data=[line[6:] for line in block.splitlines() if line.startswith("data: ")]
                if data:
                    metadata.append(json.loads("\n".join(data)))
            assert turns and "event: transcription" in sse and "event: asr_metadata" in sse
            assert all(p.get("schema_version")==1 for p in metadata)
            result=dict(case_id=case["id"],case_pcm_sha256=case["pcm_sha256"],http_requests=len(responses),
                        accepted_turns=len(turns),transcript=" ".join(t["transcript"] for t in turns),
                        sse_payloads=len(metadata),all_sse_payloads_schema_1=True,
                        manual_route_test="Off (test header only; not a physical phone observation)",
                        scope="Isolated HTTP/SSE smoke test; no browser, physical microphone or bot action",passed=True)
            (DATA/"http-smoke.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n","utf8")
            print(json.dumps({k:v for k,v in result.items() if k!="transcript"}),flush=True)
        finally:
            server.engine.clear()
            server.shutdown()
            thread.join()
            checks.work.shutdown(wait=True)


if __name__=="__main__":
    main()
