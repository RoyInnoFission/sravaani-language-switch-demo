"""Exact, per-take reuse only. Never cache decisions or advancing stream state."""
from functools import lru_cache
import numpy as np
from playback.preservation import Protected


class Economy(Protected):
    def __init__(self,model,config):
        super().__init__(model,config)
        original=self.local.speech_regions
        @lru_cache(maxsize=12)
        def regions(data):
            return original(np.frombuffer(data,"<i2"))
        def lookup(x,*,start=0,audit=None):
            if audit is not None or start or x.dtype!=np.dtype("<i2") or len(x)>64000:
                return original(x,start=start,audit=audit)
            return [dict(r) for r in regions(x.tobytes())]
        self.local.speech_regions=lookup
        self.bank_cache=lru_cache(maxsize=12)(self.ev.enc.inspect_guard)
        self.ev.enc.inspect_guard=self.bank_cache
        self.region_cache=regions

    def discard_audio(self):
        self.bank_cache.cache_clear()
        self.region_cache.cache_clear()
        self.ev.enc.__dict__.pop("inspect_guard",None)
        self.bank_cache=None
        super().discard_audio()
