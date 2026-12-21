"""Handwritten policy fixtures. No model, audio, inferred labels or generated speech."""
from playback.endpoint_lab import CONTEXT, policy
from playback.hybrid_endpoint import decide, tokens
from playback.speaking_pace import SpeakingPace
from playback.turn_endpoint import contextual_policy, endpoint_pause_ms


def waits(kind,text,score,gaps=()):
    # Compare intended silence targets given the same hypothetical evidence.
    # No CTC tail, secondary VAD onset, packet quantization or processing delays.
    rows=[dict(text=text)]
    voice=len(text.split())*400
    base=endpoint_pause_ms(rows,expecting_short=kind=="confirmation",internal_pauses_ms=gaps)
    prior=SpeakingPace().policy(rows,voice,gaps,base,score,last_burst_ms=400)
    prior=contextual_policy(prior,rows,CONTEXT[kind],gaps=gaps)
    result={"A":prior["wait_ms"]}
    for k in "CDE":
        result[k]=policy(k,kind,score,text,prior["pace_wpm"],max(gaps,default=0))[0]
    result["G"]=decide(kind,score,tokens(text),prior,gaps,voice,False,True)["wait_ms"]
    return result


def repairs(gap):
    # The caller continues at two marked pauses and yields after the replacement.
    for kind,first,last in (("doctor","ডাক্তার ক","ডাক্তার খ"),
                            ("datetime","আজ","কাল বিকেল"),
                            ("datetime","সকাল দশটায়","সকাল এগারোটায়")):
        for marker in ("না","মানে","আসলে","সংশোধন"):
            middle=first+" "+marker
            a=waits(kind,first,.95)
            b=waits(kind,middle,.95,[gap])
            c=waits(kind,middle+" "+last,.95,[gap,1450])
            yield {k:a[k]>gap and b[k]>1450 and c[k]<=3000 for k in a}


def report():
    print("Scripted policy targets in ms, ordered A C D E G")
    for name,kind,text,score in (
        ("negative","confirmation","না",.08),
        ("thanks","confirmation","ধন্যবাদ",.23),
        ("question","question","কখন আসব",.95),
        ("unfinished","general","আমি কালকে",.95),
        ("connector","general","কিন্তু",.95),
        ("digits-part","phone","এক দুই তিন চার পাঁচ",.95),
        ("digits-full","phone","০১২৩৪৫৬৭৮৯",.95),
        ("description","description","সর্দি হচ্ছে",.95),
        ("separate","general","আমি আসব",.95)):
        print(name,*waits(kind,text,score).values())
    for gap in (650,850,1150,1450):
        cases=list(repairs(gap))
        print("repairs",gap,"of",len(cases),*(sum(row[k] for row in cases) for k in "ACDEG"))


if __name__=="__main__":
    report()
