"""Session-local CTC hypotheses. Speaker decisions promote or erase whole spans."""
from collections import deque


class AttributedASR:
    def __init__(self, asr):
        self.asr = asr
        self.pending = None
        self.caller = deque(maxlen=96)
        self.cached = None
        self.decoded = self.discarded = self.failed = 0

    def summary(self):
        return dict(decoded=self.decoded, erased=self.discarded, failed=self.failed)

    def recognize(self, start, pcm):
        # The speaker job is already running. No shared language, caption,
        # endpoint or dialogue state is touched by this untrusted pass.
        self.pending = None
        scores = self.asr.emissions(pcm)
        pieces = self.asr.timed_pieces(pcm, "mixed", scores=scores)
        end = start + len(pcm)//2
        tokens = tuple((start + t, token) for t, token in pieces if 0 <= t < end-start)
        self.pending = (start, end, tokens, scores)
        self.decoded += 1

    def resolve(self, start, end, caller):
        candidate, self.pending = self.pending, None
        if candidate is None:
            return
        if not caller or candidate[:2] != (start, end):
            self.discarded += 1
            return
        self.caller.append(candidate[:3])
        self.cached = (start, end, candidate[3])

    def advance(self, base):
        while self.caller and self.caller[0][0] < base:
            self.caller.popleft()
        if self.cached and self.cached[0] < base:
            self.cached = None

    def scores(self, start, end):
        if self.cached and self.cached[:2] == (start, end):
            return self.cached[2]

    def caption(self, start, end, language):
        # Use only complete, approved windows inside this decoder span.
        # Give the normal full-context pass the final say at a pause.
        ids = [token for a, b, tokens in self.caller if start <= a and b <= end
               for t, token in tokens if a <= t < b]
        if ids:
            text = self.asr.sp.decode(ids).strip()
            if text:
                return {"text": text, "language": language, "agreed_words": 0}
