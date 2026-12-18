from playback.live_decoder import HOP, RATE, Stream


class MicrophoneStream(Stream):
    """Use speech-aware endpoints for live capture; retain the normal final decoder."""

    def __init__(self, model, language):
        super().__init__(model, language)
        self._vad_key = None
        self._regions = []
        self._preview = []
        self._preview_key = None
        self._discard = 0

    def _speech(self):
        key = (self.base, len(self.pcm))
        if key != self._vad_key:
            self._regions = self.model.speech_regions(self.pcm)
            self._vad_key = key
        return self._regions

    def cut(self):
        if len(self.pcm) < 2 * HOP:
            return 0
        # Let short hesitations pass. Keep two whole cells of background after
        # the last padded speech region before committing the utterance.
        end = len(self.pcm) // HOP * HOP
        regions = self._speech()
        # Avoid sending an entire stretch of fan noise through the encoder when
        # the speaker returns. Keep 1.44 s for quiet onsets and use absolute time.
        if not regions and not self.cells and end > 3 * HOP:
            self._discard = end - 3 * HOP
            return self._discard
        if regions and end - regions[-1]["end"] >= 2 * HOP:
            return end
        return super().cut()

    def render(self, pcm, final, refine=False):
        if final:
            self._preview = []
            if self._discard:
                self._discard = 0
                self.covered = 0
                return []
            return super().render(pcm, True, refine)
        if not len(pcm):
            self.covered = 0
            return []
        if len(pcm) < HOP or not self._speech():
            self.covered = 0
            return []
        spans = super().render(pcm, False)
        if any(s["text"].strip() for s in spans):
            return spans
        # While waiting for the first full centered crop, show a provisional
        # transcript in the initial language. It never enters the routing state.
        preview_key = (self.base, len(pcm) // HOP)
        if (self._preview_key != preview_key and not self._preview
                and self.covered < 3 * HOP):
            self._preview_key = preview_key
            text = self.model.asr.transcribe(pcm.tobytes(), self.language)
            self._preview = [{"start":self.base/RATE, "end":(self.base+len(pcm))/RATE,
                              "language":self.language, "text":text}] if text else []
        return self._preview or spans
