"""Run the served renderer in an isolated tab with deterministic packet inputs."""
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

HOOK = """
  const s={draftWords:[],exclusions:[],committed:[],turns:[],heldCount:0,
           draftThrough:0, checkRows:new Map(),partial:[],detectLanguage:true};
  window.replay = ({through,rows,turn,ranges=[],exclude=[]})=>{
    s.draftThrough=through;
    s.exclusions=exclude;
    if(rows) reviseDraft(s,{replace_from:0,rows});
    if(turn){
      s.turns.push(turn);
      s.committed.push(...ranges);
      addTurn(s,turn,through/rate);
    }
    paintDraft(s);
    return [el("micCaption").textContent,...Array.from(el("micTurns").children,
      r=>r.querySelector(".words").textContent)];
  };
"""


def run(page, port):
    page.goto(f"http://127.0.0.1:{port}/#microphone")
    source = Path("playback/mic.js").read_text("utf8").replace("127.0.0.1:17863", f"127.0.0.1:{port}")
    assert any(source in s for s in page.locator("script").all_text_contents())
    page.add_script_tag(content=source.replace("  let current = null;", "  let current = null;"+HOOK))
    phrase = "please check the appointment again tomorrow"
    rows = [dict(start=i*4800, text=w) for i,w in enumerate(phrase.split())]

    def replay(**packet):
        return page.evaluate("p=>window.replay(p)", packet)

    assert replay(through=26000, rows=rows) == [phrase]
    t = dict(id=1, endpoint_s=2, transcript="ক খ", language="bn")
    assert replay(through=32000, turn=t, ranges=[dict(start=0,end=1.9)]) == ["",phrase]
    assert page.locator("#micTurns .turn-state").inner_text() == "Provisional"
    expected = [phrase]
    for i, text in enumerate(["না","जी","okay"], 2):
        start = i*32000
        rows.append(dict(start=start,text=text))
        assert replay(through=start+5000, rows=rows) == [text,*expected]
        expected.insert(0,text)
        result = replay(through=start+24000, turn=dict(id=i, endpoint_s=start/16000+1.5,transcript=text),
                        ranges=[dict(start=start/16000,end=start/16000+.5)])
        assert result == ["",*expected], result
    result = replay(through=160000, exclude=[[9600,14400]])
    assert result[-1] == phrase.replace(" the ", " ")
    print("9 DOM snapshots passed, including late exclusion and three subsequent replies")


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="chrome")
        run(browser.new_page(), int(sys.argv[1]))
        browser.close()
