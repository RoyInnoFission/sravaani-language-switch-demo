"""Review-only simulated dialogue. No network, records, bookings or clinical actions."""
from playback.preservation import context
from playback.hybrid_endpoint import correction


class Rehearsal:
    def __init__(self):
        self.slot="general"
        self.revisions=[]
        self.prompt=""
        self.playing=False
        self.partial=""
        self.interrupted=False

    def ask(self,question,state=""):
        self.slot,_=context("auto","general",question,state)
        self.prompt=question
        self.playing=True
        return self.slot

    def hear(self,draft):
        self.partial=draft
        if draft and self.playing:
            self.interrupted=True
            self.playing=False

    def observe(self,words,status):
        self.partial=""
        self.playing=False
        if status!="complete" or not words.strip():
            return "Please repeat that alone."
        self.revisions.append((self.slot,words))
        if correction(words) or self.slot in ("doctor","datetime","phone"):
            return "Please confirm the corrected details." if correction(words) else "Please confirm that detail."
        return "Review this answer before continuing."
