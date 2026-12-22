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
        self.failed=None
        self.floor=0

    def retry(self,session):
        if not self.failed or self.confirmed or self.pending.ready:
            raise ValueError("No failed setup reply")
        if self.pending.first is not None:
            self.pending.seen=1
            self.pending.reason="candidate · need second reply"
            self.intervals=self.intervals[:1]
        else:
            self.pending=Opening(True)
            self.intervals=[]
            self.bank=None
        self.floor=len(session.raw)//2
        self.failed=None

    def consider(self,session,card):
        if self.confirmed or self.failed or self.pending.seen>=2:
            return
        boundary=card.get("boundary") or {}
        if boundary.get("forced",True):
            return
        a,b=max(self.floor,card["sample_start"]),card["sample_end"]
        if b<=a:
            return
        if self.bank is None:
            self.bank=SimpleNamespace(model=session.local,enc=session.ev.enc)
        self.intervals.append((a,b))
        self.pending.consider(self.bank,pcm(session.raw,a,b),a)
        if not self.pending.ready and (self.pending.seen==2 or self.pending.first is None):
            self.failed=self.pending.seen
            # A conflicting voice invalidates both replies. Insufficient
            # evidence alone permits retrying just the second reply.
            if self.pending.reason in ("opening conflict","inconsistent opening tiles"):
                self.pending.first=None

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
        if self.failed:
            return "retry"
        if self.pending.ready:
            return "confirm"
        return ("first","second","retry")[self.pending.seen]


def supported(scores,anchors):
    """Every window must be closer to same-reference agreement than the floor.
    Screening hypothesis only. Never override a trained denial or unknown tile.
    """
    for key in ("ecapa","wespeaker"):
        values=scores.get(key,[])
        if len(values)!=2 or not all(.20<=x<=1.00001 for x in values):
            return False
        mutual=float(anchors[0][key]@anchors[1][key])
        if not .20<=mutual<=1.00001 or not sum(values)>.20+mutual:
            return False
    return True


def corroborate(session,card):
    """Require full clean evidence and independent checks of the two signals.
    Derived signals are correlated and cannot certify purity.
    """
    bank=session.ev
    probes=card["speaker"].get("probes",[])
    if len(bank.anchors)!=2 or not probes:
        return False
    for p in probes:
        if not supported(p.get("scores",{}),bank.anchors):
            return False
        a,b=p["start"],p["end"]
        y=pcm(session.extracted,a,b)
        if b<=a or len(y)!=b-a:
            return False
        check=bank.enc.inspect_guard(y.tobytes())
        if not clean(check,len(y)):
            return False
        v=check[0]
        scores,match=bank.enc.compare(bank.anchors,v,len(y))
        if not match or not supported(scores,bank.anchors):
            return False
        if not all(consistent(bank.enc,anchor,v) for anchor in bank.anchors):
            return False
    return True


REVIEW_COVERAGE = .50


def matching_fraction(probes):
    """Count clean matching speech by duration. A clean mismatch vetoes review."""
    total=matched=0
    for p in probes:
        n=p.get("end",0)-p.get("start",0)
        if n<=0:
            return 0.
        total+=n
        if p.get("clean"):
            if p.get("match") is not True:
                return 0.
            matched+=n
    return matched/total if total else 0.


def classify(card,activation,confirmed):
    """No guess from a missing score. Use complete raw coverage and routed activity."""
    if not card["text"].strip():
        return "empty"
    probes=card["speaker"].get("probes",[])
    if not confirmed or activation is None or not probes or any(p["start"]<activation for p in probes):
        return "unassigned"
    speaker=card["speaker"]
    if (speaker.get("status") in ("overlap","incomplete_coverage")
            and card.get("recognition") in ("VoxLock","raw then VoxLock")
            and matching_fraction(probes)>=REVIEW_COVERAGE):
        return "partial"
    if speaker.get("status") in ("overlap","speaker_conflict"):
        return "conflict"
    if (speaker.get("presence") and speaker.get("status")=="all_windows_match"
            and card["recognition"] in ("VoxLock","raw then VoxLock") and (card.get("boundary") or {}).get("offset") is not None
            and not (card.get("boundary") or {}).get("forced",True)):
        return "complete"
    return "uncertain"

def preview_supported(session):
    """Recheck a bounded in-progress span. Never lend identity from a prior turn."""
    from playback.ablation import tiles
    from playback.speech_check import MIN_BRIEF_PROBE
    bank=session.ev
    a=max(session.cursor,session.activation)
    b=len(session.routed)//2
    if b-a<MIN_BRIEF_PROBE or not bank.anchors:
        return False
    raw=pcm(session.raw,a,b)
    regions=session.local.speech_regions(raw)
    if not regions or len(raw)-regions[0]["start"]>80000:
        return False
    probes=[]
    for left,right,weak in tiles(regions):
        p=dict(start=left,end=right)
        probes.append(p)
        if weak or right-left<MIN_BRIEF_PROBE:
            continue
        result=bank.enc.inspect_guard(raw[left:right].tobytes())
        if not clean(result,right-left):
            continue
        _,match=bank.enc.compare(bank.anchors,result[0],right-left)
        if not match:
            return False
        p.update(clean=True,match=True)
    return matching_fraction(probes)>=REVIEW_COVERAGE
