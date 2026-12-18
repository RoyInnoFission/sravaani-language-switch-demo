"""Replays on BanSpeech, split before inference. Text labels are local judgments."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
P = ROOT / ".local-demo/bn-turn"
OPEN = [13,18,33,36,43,44,48,56,57,60,65,70,71,73,79,81,88,91,92,102,104,115,120,121,124,
        127,135,139,150,152,154,159,162,163,166,172,173,180,189,190,197,200,203,206,207,
        213,220,224,232,259,266,287,334,335,380,410,412,446,472,505,526,547,558,560,568,593,
        594,617,656,675,686,693,720,745,753,805]
DONE = [0,4,6,8,12,21,23,24,27,28,30,37,41,47,51,59,62,63,67,69,76,77,82,87,89,95,96,
        99,106,108,112,119,133,134,137,145,146,147,151,168,171,175,178,179,183,193,194,235]


def read(i):
    row = INDEX[i]
    audio, sr = sf.read(P/(row['sha']+'.wav'), dtype="int16")
    assert sr == 16000 and hashlib.sha256(audio.tobytes()).hexdigest() == row['sha']
    return audio


def cases():
    assert len(INDEX) == 810 and not set(OPEN).intersection(DONE)
    for kind, group in [('done', DONE), ('open', OPEN)]:
        for j,i in enumerate(group):
            yield kind, i, j % 4 == 0, read(i), None
    for i, row in enumerate(INDEX):
        if row['gap'] >= .32:
            a,b = max(row['gaps'], key=lambda g:g[1]-g[0])
            x = read(i)
            yield 'natural', i, False, x, b
            yield 'extended', i, False, np.r_[x[:a],np.zeros(32000-(b-a),dtype='int16'),x[b:]], a+32000
    done = [i for j,i in enumerate(DONE) if j%4]
    for i,k in zip(done[::2],done[1::2]):
        x = read(i)
        yield 'separate', i, False, np.r_[x,np.zeros(20800,dtype='int16'),read(k)], len(x)+20800


def replay(model, stream_type, kind, i, dev, audio, resume, paced):
    gold = INDEX[i]['end']/16000
    stream = stream_type(model, browser_preview=True)
    x = np.r_[audio,np.zeros(72000,dtype='int16')]
    start = time.perf_counter()
    offset, turns, drafts, costs = 0, [], [], []
    batch = 2560
    while offset < len(x):
        end = min(offset + batch, len(x))
        if paced:
            time.sleep(max(0., start + end/16000 - time.perf_counter()))
            end = min(len(x),offset+61440,max(end,int((time.perf_counter()-start)*100)*160))
        t0 = time.perf_counter()
        out = stream.feed(x[offset:end].tobytes(), final=end==len(x))
        wall = time.perf_counter()-start
        costs.append(round(1000*(time.perf_counter()-t0)))
        if out.get('live_pause'):
            value = [out['live_pause'], ' '.join(r["text"] for r in out['partial'])]
            if not drafts or drafts[-1]!=value:
                drafts.append(value)
        for turn in out['turns']:
            turns.append(dict(text=turn['transcript'], lang=turn['language'], wall=round(wall,4),
                              reason=turn['reason'], speech=turn['last_speech_s'], end=turn['endpoint_s'],
                              policy=turn.get('pause_policy')))
        offset = end
        batch = min(2560, out.get('samples_to_endpoint') or 2560)
        if offset>=len(audio) and turns and not stream.open_turn:
            break
    return dict(kind=kind, i=i, sha=INDEX[i]['sha'], dev=dev, paced=paced, gold=gold,
                resume=resume/16000 if resume else None, turns=turns, drafts=drafts,
                peak_ms=max(costs), compute_ms=sum(costs))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('tag')
    parser.add_argument('--dev',action='store_true')
    parser.add_argument('--only',nargs='+')
    args=parser.parse_args()
    os.environ.update(SRAVAANI_HI_FINAL="precision", SRAVAANI_EN_FINAL="whisper",
                      SRAVAANI_MATCH_TRANSCRIPT_LANGUAGE="on", SRAVAANI_CALLER_ISOLATION="off")
    from playback.turn_routing import TurnModel, TurnStream
    from voicebot_worker import warm_final_models
    model=TurnModel()
    warm_final_models()
    print('ready',flush=True)
    with (P/(args.tag+'.jsonl')).open('x',encoding='utf8') as f:
        for kind,i,dev,audio,resume in sorted(cases(),key=lambda c:not c[2]):
            if args.dev and not dev or args.only and kind not in args.only:
                continue
            result=replay(model,TurnStream,kind,i,dev,audio,resume,kind=='done')
            f.write(json.dumps(result,ensure_ascii=False)+'\n')
            f.flush()
            print(kind,i,len(result["turns"]),result["compute_ms"],flush=True)


if __name__ == "__main__":
    INDEX=json.loads((P/'index.json').read_text('utf8'))
    main()
