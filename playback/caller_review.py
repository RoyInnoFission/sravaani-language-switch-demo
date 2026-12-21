"""Local display decisions only. Never grant action authority."""
from types import SimpleNamespace
from playback.preservation import Opening,consistent
from playback.integrated import clean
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


def corroborate(session,card):
    """A display match needs both enrolled voices on each aligned output tile.
    The two channels are correlated. This cannot establish identity or purity.
    """
    bank=session.ev
    probes=card["speaker"].get("probes",[])
    if len(bank.anchors)!=2 or not probes:
        return False
    for p in probes:
        scores=p.get("scores",{})
        if any(len(scores.get(k,[]))!=2 or not all(v>=.20 for v in scores[k])
               for k in ("ecapa","wespeaker")):
            return False
        # Require mean raw similarity to both anchors to meet their own
        # agreement in each encoder. A conservative display-only hypothesis.
        for key in ("ecapa","wespeaker"):
            agreement=float(bank.anchors[0][key]@bank.anchors[1][key])
            if not sum(scores[key])/2>=agreement:
                return False
        a,b=p["start"],p["end"]
        y=pcm(session.extracted,a,b)
        if len(y)!=b-a or not len(y):
            return False
        check=bank.enc.inspect_guard(y.tobytes())
        if not clean(check,len(y)):
            return False
        v=check[0]
        if (not bank.enc.compare(bank.anchors,v,len(y))[1]
                or not all(consistent(bank.enc,anchor,v) for anchor in bank.anchors)):
            return False
    return True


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
