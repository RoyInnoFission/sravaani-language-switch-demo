"""Offline diagnosis. Run as a separate process. No words, audio or vectors saved."""
import gc
import importlib
from pathlib import Path
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from benchmarks.paired import setup,guard,save

VERSIONS={"9B":"106bcd88f50e9c51e0af05660fcc949ff30ed879",
          "9C":"3fe806ee81d160052fdeede393d282850f60cace"}


def run(m,x,version):
    # Only these playback modules changed between the two pinned office releases.
    with TemporaryDirectory() as root:
        folder=Path(root)/"playback"
        folder.mkdir()
        files=["integrated","caller_review","studio","preservation"]
        if version:
            for name in files:
                (folder/(name+".py")).write_bytes(check_output(
                    ["git","show",version+":playback/"+name+".py"]))
        sys.path.insert(0,root)
        try:
            for name in files:
                sys.modules.pop("playback."+name,None)
            module=importlib.import_module("playback.studio")
            if version:
                assert Path(module.__file__).parent==folder
            s=module.Studio(m,str(uuid4()))
            changes=[]
            drafts=0
            for i in range(0,len(x)+2560,2560):
                if not i%40960:
                    guard()
                buf=x[i:i+2560].tobytes()
                out=s.feed(buf,not buf)
                drafts+=int(bool(out["draft"]))
                key=(out["stage"],s.role.pending.reason)
                if not changes or changes[-1]!=key:
                    changes.append(key)
            values=[(c["sample_end"],c["text"]) for c in s.cards.values()]
            report=dict(draft_packets=drafts,changes=changes,cuts=[a for a,_ in values],
                        words_present=[bool(t) for _,t in values])
            s.discard_audio()
            return values,report
        finally:
            sys.path.pop(0)


if __name__=="__main__":
    m,tests=setup(sys.argv[1])
    _,x,spans,_=tests[0]
    if "--current" in sys.argv:
        audio=x[:spans[2][4]]
        _,full=run(m,audio,None)
        # Diagnostic only. Test starting at the last long speech interval
        # within reply one. No stitching or automatic reference selection.
        regions=m.speech_regions(audio[:spans[0][2]])
        start=max((r["start"] for r in regions if r["end"]-r["start"]>=48000), default=0)
        print("current",full,flush=True)
        reports={"whole":full}
        if start:
            _,focused=run(m,audio[start:],None)
            reports["focused"]=focused
            print("focused",focused,flush=True)
        save("guided-current",reports)
        sys.exit()
    original=None
    reports={}
    for tag,version in VERSIONS.items():
        values,r=run(m,x[:spans[2][4]],version)
        if original is None:
            original=values
        r["equal_to_9b"]=values==original
        reports[tag]=r
        save("guided",reports)
        print(tag,r,flush=True)
        gc.collect()
