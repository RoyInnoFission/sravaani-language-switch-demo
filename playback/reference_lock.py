"""Session-local continuity invariants for the office microphone."""
from types import MappingProxyType


class ContinuityError(RuntimeError):
    pass


class ReferenceLock:
    """Keep the enrollment objects and inference stream for exactly one take."""

    def __init__(self,session):
        bank=session.ev
        if (not session.role.confirmed or len(bank.anchors)!=2 or bank.sample is None
                or len(bank.sample)!=48000 or bank.anchor_ids[0]>=bank.anchor_ids[1]):
            raise ContinuityError("Invalid reference")
        for voice in bank.anchors:
            for value in voice.values():
                if hasattr(value,"setflags"):
                    value.setflags(write=False)
        bank.anchors=tuple(MappingProxyType(dict(v)) for v in bank.anchors)
        self.anchors=bank.anchors
        self.sample=bank.sample
        self.sample.setflags(write=False)
        self.pipe=session.pipe
        self.stream=None
        self.at=None
        self.confirmed_at=len(session.raw)//2

    def check(self,s):
        if (not s.role.confirmed or s.ev.anchors is not self.anchors or s.ev.sample is not self.sample
                or s.pipe is not self.pipe or not s.pipe.force or s.pipe.ev is not s.ev):
            raise ContinuityError("Reference lost")
        if self.stream is None and s.activation is not None:
            if s.activation<self.confirmed_at or not s.pipe.stream:
                raise ContinuityError("Invalid activation")
            self.stream=s.pipe.stream
            self.at=s.activation
        if (s.activation!=self.at or s.pipe.stream is not self.stream or
                s.pipe.count!=int(self.stream is not None)):
            raise ContinuityError("Isolation lost")
