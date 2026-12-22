"""Phase 6B. Only used by the dedicated local endpoint lab and paired replay."""
from time import perf_counter as clock
from unicodedata import normalize

from playback import live_lab as lab
from playback import hybrid_endpoint as hybrid
from playback.turn_routing import RATE, VAD_FRAME

CONTEXT={"confirmation":"confirmation","question":"faq","doctor":"doctor","datetime":"doctor",
         "phone":"doctor","description":"symptoms","general":"faq"}
TAGS={"correct","premature","late","merged","fragmented","hesitation","missing",
      "recognition","delay","correction"}
ANSWERS={"হ্যাঁ","না","ঠিক আছে","ধন্যবাদ","হবে","পারব","জি","হ্যা","हाँ","नहीं","yes","no"}
OPEN={"আমি","আমার","মানে","আসলে","কিন্তু","তারপর","এবং","যদি","ডাক্তার","কারণ","উম","একটা"}
ENDINGS={"চাই","বসবেন","হবে","যাবে","লাগবে","পারব","আছে","দিন","করব","দেখাবো","দেখাব"}


def policy(arm,kind,score,words,wpm,gap,weak=False):
    """Decide from one stable candidate. No state from a prior turn's Smart score."""
    if arm=="B":
        return 600,"fixed","unknown"
    if arm=="C":
        complete=score is not None and score>=.5 and not weak
        return (500,"smart","complete") if complete else (2000,"smart bound","incomplete")
    extra=min(400,max(0,round((120-(wpm or 120))*5),round(gap-400)))
    firm=not weak and score is not None and score>=.80
    low=weak or score is None or score<.40
    wait,reason,state=((500,"strong acoustic","complete") if firm else
                       (1600+extra,"weak completion","incomplete") if low else
                       (900+extra,"acoustic grey zone","uncertain"))
    if arm in ("E","F"):
        if kind=="confirmation" and not low:
            wait=320 if firm else 400
            reason="expected confirmation"
        elif kind in ("doctor","datetime","phone") and not low:
            wait=min(1000,(800 if firm else 900)+extra)
            reason="entity grace"
        elif kind=="question" and not low:
            wait=500 if firm else min(1000,600+extra)
            reason="expected question"
        elif kind=="description":
            wait=max(wait,1000+extra)
            reason="description pace"
    if arm=="F" and words and not weak:
        tokens=normalize("NFC",words.casefold()).strip(" ।!?.,…").split()
        if tokens:
            last=tokens[-1]
            phrase=" ".join(tokens)
            numbers=sum(ch.isdecimal() for ch in phrase)
            if (last in OPEN or (kind=="phone" and 0<numbers<10) or
                (len(tokens)>1 and last in {"কাছে","দশটার","করতে","দেখাতে","কালকে","আজকে"})):
                wait,reason,state=max(wait,1800+extra),"continuation grace","incomplete"
            elif score is not None and score>=.40:
                if phrase in ANSWERS and kind in ("confirmation","general"):
                    wait,reason,state=(320 if kind=="confirmation" else 500),"brief answer","complete"
                elif kind in ("doctor","datetime") and len(tokens)<=4:
                    wait,reason,state=min(1000,800+extra),"requested entity","possible answer"
                elif last in ENDINGS and len(tokens)>=2 and kind in ("general","question"):
                    wait,reason,state=550,"closing predicate","likely complete"
    return min(2400,wait),reason,state


class EndpointTurns(lab.LabTurns):
    def __init__(self,model,config,guard):
        super().__init__(model,config,guard)
        self.arm,self.expected=config["endpoint"]
        self.stability=hybrid.Stability()
        self.details={}
        self.turn_onset=None
        if self.arm in "CDEFG":
            self.minimum_pause=320
        self.events=[]
        self.windows=[]
        self.current={}
        self.seen=None
        self.score_fn=self.model.completion_model
        self.model.completion_model=self.evaluate if self.score_fn else None
        self.candidate=None
        self.processed=0

    def evaluate(self,pcm):
        t=clock()
        value=self.score_fn(pcm)
        self.events.append(dict(type="smart",at=self.candidate,through=self.processed,
                                start=self.candidate+2000-len(pcm),score=value,
                                cost=round((clock()-t)*1000,2)))
        return value

    def paused_candidates(self,pcm,regions,*,closing=False):
        end=regions[-1]["end"]
        self.candidate=self.base+end
        rows=super().paused_candidates(pcm,regions,closing=closing)
        key=self.pause_key
        # Score otherwise skipped eligible pauses once, never at a forced stop.
        if self.arm in "CDEFG" and key not in self.completion_scores and not closing:
            length=sum(r["end"]-r["start"] for r in regions)
            if (not regions[-1].get("tentative") and length>=5*VAD_FRAME
                    and len(pcm)>=end+2000):
                right=end+2000
                self.completion_scores[key]=self.evaluate(pcm[max(0,regions[0]["start"]-2000,right-8*RATE):right])
        score=self.completion_scores.get(key)
        gaps=[(r["start"]-l["end"])/16 for l,r in zip(regions,regions[1:])]
        words=" ".join(r["text"] for r in self.pause_result[0])
        voiced=sum(r["end"]-r["start"] for r in regions)/16
        lex=hybrid.tokens(words)
        stable=self.stability.observe((self.base,key),lex,self.base+len(pcm))
        legacy=self.pause_policy.get("hybrid_source",self.pause_policy)
        detail=hybrid.decide(self.expected,score,lex,legacy,gaps,voiced,
                             regions[-1].get("tentative",False),stable)
        if self.arm=="G" and self.pause_policy.get("cue") not in ("possible_onset","bn_possible_onset"):
            self.pause_policy={**legacy,**detail,"hybrid_source":legacy}
            self.pause_samples=16*detail["wait_ms"]
        options=detail["alternatives"]
        if self.arm!="G":
            options=[] if self.arm=="B" else [["adaptive "+legacy.get("cue","unknown"),legacy.get("wait_ms")]]
            if self.arm in "DEF":
                options.append(["acoustic only",policy("C",self.expected,score,words,None,0,
                                                      regions[-1].get("tentative",False))[0]])
        self.details=dict(draft_flags=detail["draft_flags"],voiced_ms=voiced,
                          pace_wpm=detail["pace_wpm"],pauses=gaps,stable=stable,
                          entity=detail["entity"] and self.arm in "AEFG",number_state=detail["number_state"],
                          alternatives=options)
        if self.arm in "CDEF" and self.pause_policy.get("cue") not in ("possible_onset","bn_possible_onset"):
            wait,cue,state=policy(self.arm,self.expected,score,words,self.pause_policy.get("pace_wpm"),
                                  max([self.pace.gap_ms,*gaps]),regions[-1].get("tentative",False))
            self.pause_policy=dict(self.pause_policy,wait_ms=wait,cue=cue,thought=state,completion_score=score)
            self.pause_samples=16*wait
        return rows

    def pause_boundary(self,pcm,regions):
        previous,boundary=super().pause_boundary(pcm,regions)
        self.windows=[dict(start=self.base+r["start"],end=self.base+r["end"],
                           tentative=bool(r.get("tentative"))) for r in regions]
        self.frames.append(dict(base=self.base,windows=self.windows))
        self.decision=None
        self.current={}
        if previous is not None:
            matched=self.pause_key and self.base+self.pause_key[-1][1]==previous
            p=(self.pause_policy if matched else self.held_policy if previous==self.last_voice else None) or {}
            cue=p.get("cue","waiting")
            state=("complete" if cue in ("question","bn_complete","explicit_reply","likely_complete")
                   else "incomplete" if cue in ("unfinished","thinking","hesitation","bn_uncertain",
                   "likely_unfinished","bn_continuation","word_fragment") else "uncertain")
            if self.arm=="B":
                p=dict(wait_ms=600,thought="unknown")
                cue="fixed"
            onset=next((r["start"] for r in self.windows if r["start"]<previous),None)
            # A rolling buffer may no longer contain the start of a long explanation.
            if self.turn_onset is None or self.turn_onset>=self.base:
                self.turn_onset=onset
            info=self.details if matched else dict(draft_flags=[],voiced_ms=None,pace_wpm=p.get("pace_wpm"),
                pauses=[],stable=None,entity=None,number_state=None,alternatives=[])
            self.current=dict(info,context=self.expected,onset=self.turn_onset,
                              offset=previous,wait=p.get("wait_ms"),reason=cue,
                              thought=p.get("thought",state),score=p.get("completion_score"),
                              silence=max(0,(self.processed-previous)/16))
            if boundary is not None:
                self.decision=(previous,boundary,clock(),dict(self.current))
            signature=(previous,cue,p.get("wait_ms"))
            if signature!=self.seen and p.get("wait_ms"):
                self.events.append(dict(type="candidate",at=previous,**self.current))
                self.seen=signature
        return previous,boundary

    def advance(self,n,disposition="no_vad"):
        if disposition not in ("no_vad","pending_turn") and self.current:
            at=self.base+n
            prev=self.current.get("offset",self.observed_end)
            timed=self.decision and self.decision[1]==at
            tick=self.decision[2] if timed else clock()
            info=self.decision[3] if timed else self.current
            self.events.append(dict(info,type="end",at=at,offset=prev,forced=not timed,
                disposition=disposition,empty=disposition!="unguarded",silence=(at-prev)/16 if prev is not None else None,
                packet_ms=(self.processed-at)/16,compute_ms=round((tick-self.begin)*1000,2) if timed else None,
                finalize_ms=round((clock()-tick)*1000,2) if timed else None))
            self.seen=None
            self.details={}
            self.turn_onset=None
            self.stability=hybrid.Stability()
        return super().advance(n,disposition)

    def feed(self,data,final=False):
        self.begin=clock()
        self.events=[]
        self.frames=[]
        self.processed+=len(data)//2
        self.windows=[]
        return super().feed(data,final=final)


class Session(lab.Session):
    def __init__(self,model,config):
        import os
        if os.getenv("SRAVAANI_EN_FINAL")!="off" or os.getenv("SRAVAANI_VERIFY_ENGLISH")!="0":
            raise ValueError("Use the dedicated endpoint launcher")
        cfg=dict(config)
        selection=cfg.pop("endpoint")
        if (not isinstance(selection,list) or len(selection)!=2 or
                not all(isinstance(x,str) for x in selection)):
            raise ValueError("Invalid endpoint selection")
        arm,kind=selection
        if arm not in tuple("ABCDEFG") or kind not in CONTEXT or cfg.get("mode")!="C" or (
                cfg.get("speaker")!="off" or cfg.get("isolate") or cfg.get("noise")!="off" or
                not cfg.get("language") or cfg.get("adaptive")!=(arm!="B") or cfg.get("smart")!=(arm!="B")):
            raise ValueError("Invalid endpoint selection")
        cfg["context"]=CONTEXT[kind] if arm in ("A","G") else "faq"
        self.turn_class=lambda local,options,guard:EndpointTurns(local,dict(options,endpoint=(arm,kind)),guard)
        super().__init__(model,None,cfg)
        self.config["endpoint"]=[arm,kind]
        self.prior_text_id=None

    def feed(self,data,final=False):
        stream=self.stream
        out=super().feed(data,final)
        out["timeline"]=dict(frames=stream.frames,events=stream.events,
                             current=stream.current,samples=stream.processed)
        for card in out["cards"]:
            card["boundary"]=next((e for e in stream.events if e["type"]=="end"
                                  and e["at"]==round(card["end"]*RATE)),None)
            if card["boundary"]:
                card["boundary"]["empty"]=not bool(card["text"])
            if card["text"]:
                if (self.config["endpoint"][0]=="G" and self.prior_text_id is not None and
                        hybrid.correction(card["text"])):
                    card["possible_correction_of"]=self.prior_text_id
                self.prior_text_id=card["id"]
        return out
