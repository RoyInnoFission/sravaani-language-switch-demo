"""Read-only gateway client integration. Supply voice_agent/src via PYTHONPATH."""
import asyncio
import time
from uuid import uuid4

import httpx
import numpy as np
from voice_agent.turn_stream import TurnStreamClient
from benchmarks.target_phone import clip

URL = "http://127.0.0.1:18274"


async def run():
    previews = []
    latencies = []

    async def preview(*args, **kwargs):
        previews.append(bool(kwargs.get("text")))

    async with httpx.AsyncClient(trust_env=False) as client:
        health = (await client.get(URL+"/health")).json()
        assert health["adaptive_caller"] and health["primary_speaker_guard"]
        call = uuid4()
        for name in ("genuine-00", "genuine-01", "other-00", "brief-00", "other-01", "genuine-02", "brief-01"):
            stream = TurnStreamClient(client, URL, preview, call=call, endpoint_context="faq")
            data = clip(name).tobytes()+bytes(32000)
            start = time.monotonic()
            for i in range(0, len(data), 5120):
                stream.append(data[i:i+5120])
                await asyncio.sleep(max(0., start+min(i+5120, len(data))/32000-time.monotonic()))
            result = await stream.finish()
            assert result is not None
            delay = time.monotonic()-start
            latencies.append(delay*1000)
            print(name, bool(result["text"]), (result.get("speaker") or {}).get("status"),
                  "ms", round(delay*1000), flush=True)
            assert all(t["speaker"]["voice_match"] for t in result["turns"])
        print("paced ms", np.percentile(latencies, [50, 95, 99]).round().tolist())
        call = str(uuid4())
        for name, playback in [("genuine-00", False), ("genuine-01", False), ("other-00", True),
                               ("genuine-00", True), ("brief-00", True), ("echo", True)]:
            key = str(uuid4())
            caller = clip(name) if name != "echo" else np.zeros(32000, "<i2")
            agent = np.resize(clip("other-00"), len(caller))
            left = np.clip(caller.astype(float)+(.35 if playback else 0)*agent, -32768, 32767)
            data = np.stack((left, agent), axis=1).astype("<i2").tobytes()+bytes(64000)
            interrupted = False
            for seq in range((len(data)+10239)//10240+1):
                chunk = data[seq*10240:(seq+1)*10240]
                params = dict(id=key, call=call, seq=seq, final=int(not chunk), endpoint_context="faq",
                              channel_layout="caller_left", during_playback=int(playback))
                response = await client.post(URL+"/stream", params=params, content=chunk, timeout=45)
                response.raise_for_status()
                result = response.json()
                interrupted |= bool(result.get("verified_interruption"))
            print("stereo", name, bool(result["text"]), (result.get("speaker") or {}).get("status"), "interrupt", interrupted, flush=True)
            if name == "echo":
                assert not result["text"] and not interrupted


if __name__ == "__main__":
    asyncio.run(run())
