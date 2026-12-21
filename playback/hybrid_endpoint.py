"""Opt-in Phase 6B. No access to guide prompts, future audio, marks or ratings."""
from unicodedata import normalize


def tokens(text):
    folded=normalize("NFC",text.casefold()).replace("\u200d","").replace("\u200c","")
    return tuple("".join(" " if c in "।.,!?;:…—-/()\"“”" else c for c in folded).split())


def lex(text):
    return set(tokens(text))


ACK=lex("হ্যাঁ হ্যা হাঁ হ্যাঁজি হুঁ জি না নাহ ঠিক আচ্ছা ধন্যবাদ হবে পারব পারবো হুম হ্যাঁ হ্য়াঁ "
        "हाँ हाँजी जी नहीं ना धन्यवाद ठीक yes yeah yup no nope na ha haan ji okay ok thanks")
ACK.discard("হুম")  # a possible filler
PHRASES={tokens(s) for s in ("ঠিক আছে","জি হ্যাঁ","জি না","না না","হ্যাঁ হ্যাঁ","ঠিক আছে জি",
                              "ঠিক আছে ধন্যবাদ","thank you","জি thanks","ठीक है","जी नहीं","thik ache")}
CORRECT=lex("না নাহ মানে আসলে সংশোধন বরং नहीं मतलब no actually correction sorry")
LINK=lex("আর কিন্তু কারণ তাই অথবা যদি এবং তারপর যে তবে মানে আসলে সংশোধন উম হুম অ্যা "
         "और लेकिन क्योंकि मतलब and but because actually um uh")
TIME=lex("আজ কাল কালকে আগামীকাল পরশু আজকে বিকেল সকাল সন্ধ্যা tomorrow कल")
OPEN=lex("আমি আমার একটা একটু ডাক্তার ডাঃ কাছে দশটার দেখাতে করতে doctor dr डॉक्टर मुझे")
CLOSING=lex("চাই চাইছি দিন করব করবেন দেখাব দেখাবো নেব লাগবে বসবেন যাবে পারবেন চাইবো")
DIGIT=lex("শূন্য শুন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় জিরো ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট নাইন "
          "zero one two three four five six seven eight nine शून्य एक दो तीन चार पांच पाँच छह सात आठ नौ")
HOLD={"thinking","hesitation","unfinished","word_fragment","bn_continuation"}


def digit_count(words):
    return sum(sum(c.isdecimal() for c in w) + int(w in DIGIT) for w in words)


def correction(text):
    words=tokens(text)
    return len(words)>1 and words[0] in CORRECT


class Stability:
    def __init__(self):
        self.key=None

    def observe(self,regions,words,through):
        key=(regions,words)
        if key!=self.key or through<self.start:
            self.key,self.start=key,through
        return bool(words and through-self.start>=2560)


def decide(kind,score,words,legacy,gaps,voiced_ms,weak,stable):
    """One arbitration over evidence. Earlier applicable protections take precedence."""
    cue=legacy.get("cue","unknown")
    pace=legacy.get("pace_wpm")
    longest=max(gaps,default=0)
    extra=round(min(400,max(0,(120-(pace or 120))*5,longest-500)))
    firm=not weak and score is not None and score>=.50
    last=words[-1] if words else ""
    ack=(len(words)==1 and last in ACK) or words in PHRASES
    repeat=len(words)>1 and last==words[-2] and not ack
    restart=last in CORRECT and (kind!="confirmation" or not ack)
    open_tail=last in LINK or repeat or restart
    entity=kind in ("doctor","datetime","phone")
    count=digit_count(words) if kind=="phone" else 0
    evidence=[]
    for flag,label in ((not words,"empty draft"),(ack,"acknowledgment"),(stable,"stable"),
                       (repeat,"repetition"),(restart,"repair marker"),(last in LINK,"connector"),
                       (last in TIME,"temporal"),(last in OPEN,"open tail"),
                       (last in CLOSING,"final predicate"),(weak,"tentative voice")):
        if flag:
            evidence.append(label)
    acoustic=500 if firm else 1600+extra
    rules=[["acoustic",acoustic],["adaptive "+cue,legacy.get("wait_ms",1000)]]
    if entity:
        rules.append(["entity grace",1000])
    candidates=[]
    def offer(condition,label,ms,state="incomplete"):
        if condition:
            candidates.append((label,int(ms),state))
    # A repair marker in a slot answer is not a negative confirmation.
    offer(kind=="phone" and count!=10,"number incomplete or ambiguous",2400+extra)
    offer(open_tail,"repair / connector",2100+extra)
    offer(entity and (last in OPEN or not words or weak),"entity pending",1800+extra)
    offer(entity,"entity correction grace",1000+min(200,extra),"possible answer")
    # Do not turn a matching string alone into an endpoint.
    offer(not words or weak,"empty or weak evidence",max(1600,acoustic,legacy.get("wait_ms",0)))
    offer(kind=="confirmation" and ack and stable and voiced_ms>=160 and not weak,
          "stable short answer",500 if firm else 640,"complete")
    offer(kind=="confirmation" and ack and not firm,"await stable reply",1600)
    offer(kind=="confirmation","confirmation acoustics",acoustic,"complete" if firm else "uncertain")
    offer(kind=="question","question acoustics",500 if firm else 2000,"complete" if firm else "uncertain")
    if kind=="description":
        closing=last in CLOSING and firm and stable
        hold=cue in HOLD or not firm
        floor=1400 if closing and not hold else 1800+extra
        offer(True,"description finish" if closing and not hold else "description continuation",
              max(floor,min(3200,legacy.get("wait_ms",0)),min(2800,longest+300)),
              "likely complete" if closing and not hold else "possible continuation")
    # Open replies require stronger support than an isolated legacy continuation flag.
    offer(last in OPEN or last in TIME,"open clause or time",2100+extra)
    offer(cue in HOLD and (not firm or cue in {"thinking","hesitation","word_fragment"}),
          "adaptive hold",max(1800,legacy.get("wait_ms",0)))
    offer(not firm,"uncertain floor",max(acoustic,min(2600,legacy.get("wait_ms",0))))
    offer(True,"open completion",min(1100,700+extra),"likely complete")
    rule,wait,state=candidates[0]
    return dict(cue=rule,wait_ms=min(3600,wait),thought=state,completion_score=score,
                draft_flags=evidence or ["unclassified"],stable=stable,entity=entity,
                number_state=("ten" if count==10 else "incomplete or ambiguous") if kind=="phone" else None,
                alternatives=rules+[[label,ms] for label,ms,_ in candidates[1:]],
                legacy=cue,pace_wpm=pace,pauses=list(gaps),voiced_ms=voiced_ms)
