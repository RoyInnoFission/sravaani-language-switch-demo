"""Opt-in Windows microphone drill with fictitious speech only. No files or network."""
from copy import copy
import ctypes as c
import os
import time

import numpy as np

from benchmarks.phase4a import BLOCK, RATE, configure


class Header(c.Structure):
    _fields_ = [("data", c.c_void_p), ("length", c.c_uint32), ("recorded", c.c_uint32),
                ("user", c.c_size_t), ("flags", c.c_uint32), ("loops", c.c_uint32),
                ("next", c.c_void_p), ("reserved", c.c_size_t)]


def capture():
    """Queue the entire bounded buffer pool before audio starts, then consume in order."""
    import struct
    api = c.WinDLL("winmm")
    handle = c.c_void_p()
    fmt = struct.pack("<HHIIHHH", 1, 1, RATE, RATE*2, 2, 16, 0)

    def check(code):
        if code:
            raise RuntimeError(f"Microphone error {code}")

    check(api.waveInOpen(c.byref(handle), -1, fmt, 0, 0, 0))
    pool = []
    try:
        for _ in range(75):
            buf = c.create_string_buffer(BLOCK*2)
            h = Header(c.addressof(buf), len(buf))
            check(api.waveInPrepareHeader(handle, c.byref(h), c.sizeof(h)))
            pool.append((buf, h))
            check(api.waveInAddBuffer(handle, c.byref(h), c.sizeof(h)))
        print("Speak now. Capture lasts 12 seconds.", flush=True)
        check(api.waveInStart(handle))
        start = time.perf_counter()
        for buf,h in pool:
            while not h.flags & 1:
                if time.perf_counter()-start > 30:
                    raise TimeoutError("Microphone stalled")
                time.sleep(.005)
            if h.recorded != BLOCK*2:
                raise RuntimeError("Incomplete microphone block")
            yield buf.raw, start
    finally:
        api.waveInReset(handle)
        for _,h in pool:
            api.waveInUnprepareHeader(handle, c.byref(h), c.sizeof(h))
        api.waveInClose(handle)


def fixed(regions, n):
    return [(r["end"]+9600)/RATE for r,following in
            zip(regions, regions[1:] + [{"start":n}]) if following["start"]-r["end"] >= 9600]


def drill(model, blocks):
    from playback.turn_routing import TurnStream
    audio = []
    for arm in ("Smart + adaptive", "Adaptive only"):
        local = copy(model)
        if arm == "Adaptive only":
            local.completion_model = None
        stream = TurnStream(local, browser_preview=True, endpoint_context="faq")

        def feed(raw, elapsed):
            out = stream.feed(raw, final=not raw)
            for turn in out["turns"]:
                print(arm, turn["reason"], "endpoint s", round(turn["endpoint_s"], 3),
                      "available s", round(elapsed(), 3), "provisional", turn["transcript"], flush=True)

        if not audio:
            for raw,start in blocks:
                audio.append(raw)
                feed(raw, lambda: time.perf_counter()-start)
            if not audio:
                raise ValueError("No audio")
        else:
            start = time.perf_counter()
            for i,raw in enumerate(audio, 1):
                time.sleep(max(0, start+i*BLOCK/RATE-time.perf_counter()))
                feed(raw, lambda: time.perf_counter()-start)
        feed(b"", lambda: time.perf_counter()-start)
    x = np.frombuffer(b"".join(audio), "<i2")
    print("Fixed silence opportunities s (offline)", fixed(model.speech_regions(x), len(x)))


if __name__ == "__main__":
    if os.name != "nt":
        raise SystemExit("Windows microphone required")
    configure()
    from playback.turn_routing import TurnModel
    from voicebot_worker import warm_final_models
    model = TurnModel()
    if model.completion_model is None:
        raise RuntimeError("Smart Turn unavailable")
    warm_final_models()
    while input("Fictional examples only. Type MIC to capture 12 s, Enter to exit > ") == "MIC":
        drill(model, capture())
