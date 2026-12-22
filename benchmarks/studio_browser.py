"""Loopback Edge acceptance. Requires offline fictional.ps1 fixtures and Playwright.
Only synthetic audio is injected, through the Chromium microphone device.
The application server, worklet and model paths are real.
"""
import os
import sys
import wave
import time
import json
import threading
from pathlib import Path
from hashlib import sha256

os.environ.update(HF_HUB_OFFLINE="1",OMP_NUM_THREADS="1",SRAVAANI_HI_FINAL="precision",
    SRAVAANI_SMART_TURN="on",SRAVAANI_EN_FINAL="off",SRAVAANI_VERIFY_ENGLISH="0",
    SRAVAANI_REQUIRE_CALLER_MATCH="off",SRAVAANI_CALLER_FUSION="off",
    SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on",SRAVAANI_CALLER_ISOLATION="off",
    SRAVAANI_CONTEXT_TERMS="assets/context-terms.txt")
import numpy as np
from benchmarks.office_check import BASE, read
from playback.studio import Studio, Shared, StudioHandler
from playback.live_lab import LabServer
from playback.turn_routing import TurnModel
from playback.bengali_final import prepare


def fixture(retry=False):
    a,b,c,d,e=[read("test"+str(i)) for i in range(5)]
    other=read("other")
    bg=other*np.linalg.norm(c)/np.linalg.norm(other[:len(c)])
    ongoing=bg.copy()
    ongoing[:len(c)]+=c
    resumed=ongoing.copy()
    p=len(c)+24000
    resumed[p:p+len(d)]+=d
    blocks=[np.zeros(16000)]
    spans=[]
    cases=[("first",a),("second",b),("solo",c),("short",d),("repair",e),
                    *[("clean"+str(i),read("test"+str(i))) for i in range(5,9)],
                    ("other",other),("mix",c+bg[:len(c)]),("ongoing",ongoing),
                    ("resumed",resumed),("post",d)]
    if "--recovery" in sys.argv:
        cases=cases[:4]+[cases[9],cases[10],cases[11],("return1",c),("return2",d),("return3",e)]
    if retry:
        cases=[("too_short",d),*cases[:3],("other",other)]
    for label,x in cases:
        left=sum(map(len,blocks))
        spans.append((label,left,left+len(x)))
        blocks.extend([x*min(1.,31000/max(abs(x))),np.zeros(128000 if label in ("second","too_short") else 64000)])
    path=(BASE/"studio-browser.wav").resolve()
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,16000,0,"NONE",""))
        f.writeframes(np.concatenate(blocks+[np.zeros(160000)]).astype("<i2").tobytes())
    return path,spans,sum(map(len,blocks))


def main():
    from playwright.sync_api import sync_playwright
    retry="--retry" in sys.argv
    path,spans,n=fixture(retry)
    print("samples",n,"windows",spans,flush=True)
    rows=[]
    original=Studio.feed
    def feed(s,data,final=False):
        start=len(s.routed)//2
        result=original(s,data,final)
        stop=len(s.routed)//2
        active=s.activation
        if active is not None:
            assert s.pipe.stream is not None and s.pipe.count==1
            assert s.routed[2*start:]==s.extracted[2*start:]
            assert s.trace7.ranges[-1][2]=="VoxLock" or stop==active
            if not hasattr(s,"test_ref"):
                s.test_ref=(s.ev.anchors,s.ev.sample,s.pipe.stream)
            assert all(a is b for a,b in zip(s.test_ref,(s.ev.anchors,s.ev.sample,s.pipe.stream)))
        row=dict(stage=result["stage"],start=start,end=stop,activation=active,
                 reset=s.recovery.last_reset,floor=s.recovery.last_idle,
                 draft=len(result["draft"].split()),events=[])
        for item,card in zip(result["cards"],list(s.cards.values())[-len(result["cards"]):]):
            score=[]
            for r in card["speaker"]["probes"]:
                if "scores" in r:
                    score.append([round(float(np.mean(r["scores"][k])),3) for k in ("ecapa","wespeaker")])
            detail=[card["sample_end"],(card["boundary"] or {}).get("offset"),item["state"],
                    card["speaker"]["status"],card["recognition"],len(card["text"].split()),score]
            row["events"].append(detail)
            if active is not None and score and item["state"]=="complete":
                anchors=s.ev.anchors
                old=all(all(float(anchors[0][k]@anchors[1][k])<=np.mean(p["scores"][k])
                                for k in ("ecapa","wespeaker")) for p in card["speaker"]["probes"])
                print("old relative check on matched windows",old,flush=True)
            print("turn",detail,flush=True)
        if not rows or rows[-1]["stage"]!=row["stage"]:
            print("stage",stop,row["stage"],active,flush=True)
            if active is not None:
                print("agreement",[float(s.ev.anchors[0][k]@s.ev.anchors[1][k]) for k in ("ecapa","wespeaker")],flush=True)
        rows.append(row)
        if final:
            print("paths",s.trace7.ranges,"raw after activation",sum(
                p["source"]!="VoxLock" and p["end"]>(active or n) for e in s.trace7.events for p in e["ranges"]),flush=True)
            print("capture",sha256(s.raw[:2*n]).hexdigest(),len(s.raw)//2,flush=True)
        return result
    Studio.feed=feed
    with LabServer(("127.0.0.1",18257),StudioHandler) as service:
        service.engine=Shared()
        service.engine.model=TurnModel()
        prepare()
        service.authority="127.0.0.1:18257"
        threading.Thread(target=service.serve_forever,daemon=True).start()
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="msedge",headless=True,args=["--mute-audio",
                "--use-fake-ui-for-media-stream","--use-fake-device-for-media-stream",
                "--use-file-for-fake-audio-capture="+str(path),"--no-first-run"])
            page=browser.new_page()
            page.set_default_timeout(210000)
            errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto("http://"+service.authority)
            page.evaluate("""()=>{
              window.history9=[];
              const voice=document.getElementById("speaker");
              new MutationObserver(()=>{if(history9.at(-1)!==voice.innerText) history9.push(voice.innerText)})
               .observe(voice,{subtree:true,childList:true});
            }""")
            page.click("#start")
            page.wait_for_function("!document.getElementById('stop').disabled")
            started=time.monotonic()
            if retry:
                page.wait_for_selector("#retry",timeout=35000)
                assert "Reply 1" in page.inner_text("#hint")
                assert "Restart setup" in page.inner_text("#retry")
                assert page.locator("article.setup").count()==1
                page.click("#retry")
            page.wait_for_selector("#confirm",timeout=60000)
            assert "UNVERIFIED" in page.inner_text("#captionLabel").upper()
            assert page.inner_text("#draft").strip()
            assert page.locator("article.setup > p").count()>=2
            page.click("#confirm")
            page.wait_for_timeout(max(1,(n/16000-time.monotonic()+started)*1000))
            print("capture seconds",time.monotonic()-started,flush=True)
            page.click("#stop")
            page.wait_for_function("!document.getElementById('start').disabled")
            print("total seconds",time.monotonic()-started,flush=True)
            print("classes",page.locator("article").evaluate_all("els=>els.map(e=>e.className).reverse()"),flush=True)
            assert page.locator("article.complete > p").count()>0
            assert "Identity unverified" in page.locator("article.complete small").first.inner_text()
            print("browser",page.evaluate("window.history9"),page.inner_text("#hint"),errors)
            assert page.locator("article:not(.complete):not(.setup):not(.partial) > p").count()==0
            assert page.evaluate("window.history9.filter(v=>v.endsWith('Enrolled')).length") == 1
            assert not errors and "Session ended" in page.inner_text("#hint")
            assert any(r["activation"] is not None for r in rows)
            assert all(r["stage"]=="active" for r in rows if r["activation"] is not None)
            if "--recovery" in sys.argv:
                resets=sorted({r["reset"] for r in rows if r["reset"] is not None})
                print("recovery samples",resets,flush=True)
                for label,a,b in spans[-3:]:
                    events=[e for r in rows for e in r["events"] if a<e[0]<=b+40000]
                    print(label,[(e[2],e[5]) for e in events],flush=True)
                    assert len(events)==1 and events[0][2]=="complete" and events[0][5]>0
                assert resets and resets[0]<spans[-3][1]
            browser.close()
            service.shutdown()
    for label,a,b in spans:
        print(label,"max draft",max([r["draft"] for r in rows if a<r["end"]<=b+16000] or [0]))
    (BASE/("retry-trace.json" if retry else "last-trace.json")).write_text(json.dumps(rows),"utf8")


if __name__=="__main__":
    main()
