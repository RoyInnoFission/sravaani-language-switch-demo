"""Long replay on public English speakers. No words or audio saved."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import os
import numpy as np
from benchmarks.focus_panel import panel, configure
from benchmarks.target_panel import words
from benchmarks.retry_replay import edits
from playback.direct_caption import Draft, classic_exclusions
from playback.speech_check import CallerIdentity, SpeakerGuard, SpeechChecks
from playback.turn_routing import TurnModel, TurnStream
from voicebot_worker import verified_output


def main():
    configure()
    os.environ.update(SRAVAANI_CLASSIC_MIC="on", SRAVAANI_CALLER_FOCUS="off")
    model = TurnModel()
    checks = SpeechChecks(Path("models/speech-selection"))
    a, b, c = panel()
    guard = SpeakerGuard(checks, CallerIdentity(isolate_caller=False))
    stream = TurnStream(model, speaker_guard=guard, browser_preview=True, endpoint_context="faq")
    draft = Draft(model.asr)
    clips = [("opening", a[0])]+[("other", b[2]), ("caller", a[1]), ("short", a[2]),
            ("other", c[3]), ("return", a[6]), ("caller", a[8])]*4
    x = np.concatenate([np.pad(audio, (0, 40000)) for _, (audio, _) in clips])
    timings, rows, turns, committed, authorized = [], [], [], [], []
    for i in range(0, len(x), 7680):
        begin = perf_counter()
        buf = x[i:i+7680]
        change = draft.feed(buf.tobytes(), i+len(buf)==len(x))
        rows = [w for w in rows if w["start"] < change["replace_from"]]+change["rows"]
        for j in range(0, len(buf), 2560):
            r = stream.feed(buf[j:j+2560].tobytes(), final=i+j+2560>=len(x))
            turns.extend(r["turns"])
            committed.extend(r["committed"])
            authorized.extend(verified_output(r)["turns"])
        timings.append(1000*(perf_counter()-begin))
    checks.work.shutdown()
    blocked = classic_exclusions(guard.gate)
    rows = [w for w in rows if not any(lo<=w["start"]<hi for lo,hi in blocked)
            and not any(r["start"]-.1<=w["start"]/16000<r["end"]+.1 for r in committed)
            and (not turns or w["start"]/16000>=turns[0]["endpoint_s"])]
    stats = Counter()
    pos = 0
    for name, (audio, gold) in clips:
        end = pos+len(audio)
        def inside(t):
            return pos<=t["last_speech_s"]*16000<end+8000
        local = [(w["start"],w["text"]) for w in rows if pos<=w["start"]<end+8000]
        primary = [(t["last_speech_s"]*16000,t["transcript"]) for t in turns if inside(t)]
        ref = words(gold)
        hyp = words(" ".join(v for _,v in sorted(primary+local)))
        if local:
            for t,_ in local:
                print("nearest exclusion ms", round(min((min(abs(t-l),abs(t-h)) for l,h in blocked), default=-16)/16),
                      "reason", [s["reason"] for s in guard.gate.spans if s["start"]<=t<s["end"]])
        if name=="other":
            stats.update(other=1,visible=int(bool(hyp)),authorized=int(any(inside(t) for t in authorized)))
        else:
            cost,deleted = edits(ref,hyp)
            stats.update(caller=1,original=int(bool(primary)),updated=int(bool(hyp)),
                         errors=cost,deleted=deleted,words=len(ref),first=int(bool(hyp and ref and hyp[0]==ref[0])))
        print(name, round(pos/16000,1), len(primary),len(local),flush=True)
        pos = end+40000
    print(dict(stats), "through",change["through"]/16000,"combined ms/480ms",
          np.percentile(timings,[50,95,99]).round(), "rtf",sum(timings)*16/len(x))


if __name__=="__main__":
    main()
