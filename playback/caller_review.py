"""Local display decisions only. Never grant action authority."""
from types import SimpleNamespace
from playback.preservation import Opening
from playback.integrated import pcm


class Designation:
    """Keep candidates apart from active templates until the operator confirms both."""
    def __init__(self):
        self.pending=Opening(True)
        self.confirmed=False
        self.bank=None
        self.intervals=[]

    def consider(self,session,card):
        if self.confirmed or self.pending.seen>=2:
            return
        boundary=card.get("boundary") or {}
        if boundary.get("forced",True):
            return
        a,b=card["sample_start"],card["sample_end"]
        if self.bank is None:
            self.bank=SimpleNamespace(model=session.local,enc=session.ev.enc)
        self.intervals.append((a,b))
        self.pending.consider(self.bank,pcm(session.raw,a,b),a)

    def confirm(self,session):
        if self.confirmed or not self.pending.ready or not self.bank:
            raise ValueError("Two eligible answers required")
        for field in ("sample","anchors","anchor_ids","sample_id","until"):
            setattr(session.ev,field,getattr(self.bank,field))
        self.confirmed=True
        self.bank=None

    def status(self):
        if self.confirmed:
            return "confirmed"
        if self.pending.ready:
            return "confirm"
        return ("first","second","retry")[self.pending.seen]


def classify(card,activation,confirmed):
    """No guess from a missing score. Use complete raw coverage and routed activity."""
    if not card["text"].strip():
        return "empty"
    probes=card["speaker"].get("probes",[])
    if not confirmed or activation is None or not probes or any(p["start"]<activation for p in probes):
        return "unassigned"
    speaker=card["speaker"]
    if speaker.get("status") in ("overlap","speaker_conflict"):
        return "conflict"
    if (speaker.get("presence") and speaker.get("status")=="all_windows_match"
            and card["recognition"] in ("VoxLock","raw then VoxLock") and (card.get("boundary") or {}).get("offset") is not None
            and not (card.get("boundary") or {}).get("forced",True)):
        return "complete"
    return "uncertain"
