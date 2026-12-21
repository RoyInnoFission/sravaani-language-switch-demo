"""Session-local, unverified ASR. No access to caller identity or dialogue."""
import numpy as np

RATE = 16000
PACKET = 7680
LIMIT = 6*RATE


def excluded_spans(spans):
    # Only explicit non-caller classifications remove draft words. Uncertain
    # evidence still has no path into verified text or downstream permission.
    return [[s["start"], s["end"]] for s in spans
            if not s["decoder"] and s["reason"] in ("other", "competing_voice", "playback")]


def classic_exclusions(gate):
    # A single weak provisional comparison cannot identify another speaker.
    # A repeated alternate, playback or an established mismatch can.
    blocked = excluded_spans(s for s in gate.spans if not s.get("provisional_mismatch"))
    # Token centres can straddle a speaker boundary. Pad local exclusions
    # by 40 ms only, without altering the verified decoder audio.
    margin = RATE//25
    return [[max(0,a-margin), b+margin] for a,b in [*blocked, *gate.corroborated_others]]


class Draft:
    def __init__(self, asr):
        self.asr = asr
        self.pcm = bytearray()
        self.base = 0

    def decode(self, pcm, context=0):
        # Decode the full revisable span from its original onset, including
        # weak consonants. Silence never determines speaker identity.
        if not len(pcm) or np.max(np.abs(pcm.astype(np.int32))) < 32:
            return []
        pieces = self.asr.timed_pieces(pcm.tobytes(), "mixed")
        groups = []
        for sample, token in pieces:
            if not groups or self.asr.sp.id_to_piece(token).startswith("▁"):
                groups.append((sample, []))
            groups[-1][1].append(token)
        return [dict(start=self.base+t-context, text=self.asr.sp.decode(ids).strip())
                for t, ids in groups if t >= context]

    def feed(self, data, final=False):
        if len(data) % 2 or len(data) > 8*PACKET:
            raise ValueError("Invalid draft packet")
        self.pcm.extend(data)
        pcm = np.frombuffer(bytes(self.pcm), "<i2")
        replace = self.base
        context = 0
        rows = []
        if len(pcm) >= LIMIT and not final:
            # Prefer a low-energy word boundary. Re-decode the suffix with
            # its own context and never count a packet twice.
            frames = pcm[4*RATE:LIMIT].astype(np.float32).reshape(-1, 320)
            cut = 4*RATE+int(np.argmin(np.mean(frames**2, axis=1)))*320+160
            # Decode with 160 ms of right context and replay the left
            # margin for the suffix. Each token belongs to one side only.
            context = RATE*16//100
            rows.extend(w for w in self.decode(pcm[:cut+context]) if w["start"] < self.base+cut)
            self.base += cut
            del self.pcm[:2*cut]
            pcm = pcm[cut-context:]
        rows.extend(self.decode(pcm, context))
        # Seal a short reply after a quiet packet. Keep the next onset separate.
        quiet = len(pcm)-context >= PACKET and np.max(np.abs(pcm[-PACKET:].astype(np.int32))) < 32
        if final or quiet:
            self.base += len(pcm)-context
            self.pcm.clear()
        return dict(replace_from=replace, rows=rows, through=self.base+len(self.pcm)//2)
