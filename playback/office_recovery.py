"""Office-only recovery between turns. All times use the 16 kHz capture clock."""
import numpy as np

from playback.integrated import pcm

GAP = 12800  # 800 ms
PREROLL = 3200


def quiet(buf, end):
    if end < GAP:
        return False
    x = pcm(buf, end-GAP, end).astype(float).reshape(-1, 640)
    return bool(np.max(np.mean(x*x, axis=1)) < 150**2)


def clear_memory(stream):
    """Installed VoxLock Stream stores recurrent memory in h/c. Never flush
    the frame buffer, reset the clock, replace the voice or change the stream.
    Skip an incompatible implementation instead of mutating unknown state.
    """
    h, c = getattr(stream, "h", None), getattr(stream, "c", None)
    if not all(isinstance(x, np.ndarray) and x.dtype == np.float32 and
               x.flags.writeable for x in (h, c)) or h.shape != c.shape:
        return False
    for value in getattr(stream, "voice", {}).values():
        if np.may_share_memory(value, h) or np.may_share_memory(value, c):
            return False
    h.fill(0)
    c.fill(0)
    return True


class Recovery:
    def __init__(self):
        self.pending = False
        self.suppressed_at = None
        self.last_reset = None
        self.last_idle = None

    def update(self, session, events, end):
        if session.activation is None or session.stream is None:
            return
        for event in events:
            if event["display"] == "complete":
                self.pending = False
            elif event["status"] in ("overlap", "speaker_conflict") or not event["words"]:
                self.pending = True
        levels = session.levels
        if levels.get("input", 0) >= 250 and levels["routed"] < .04*levels["input"]:
            if self.suppressed_at is None:
                self.suppressed_at = end
            elif end-self.suppressed_at >= 16000:
                self.pending = True
        else:
            self.suppressed_at = None

        # The ASR may advance over suppressed background without emitting
        # a card. Do not let that raw interval veto the next isolated turn.
        if session.stream.open_turn:
            return
        base = min(session.stream.base, end)
        if base-max(session.cursor, session.activation) >= GAP:
            session.cursor = base-PREROLL
            self.last_idle = session.cursor
            session.preview = ""
            session.attempts = 0
            session.preview_blocked = False
            session.checked = -20000

        if not self.pending or end-session.activation < GAP:
            return
        if self.last_reset is not None and end-self.last_reset < 48000:
            return
        if not quiet(session.raw, end) or not quiet(session.routed, end):
            return
        session.locked.check(session)
        if clear_memory(session.pipe.stream):
            self.last_reset = end
            self.pending = False
        session.locked.check(session)
