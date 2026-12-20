"""Offline Hindi/Bengali switch replay with a linear probe on frozen SraVaani features."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from detector import RATE
from sravaani import SraVaani

ROOT = Path(__file__).resolve().parent
LAB = ROOT/".local-demo/acoustic-experiment"
LANGS = ("hi", "bn")
STEP = 3840       # 240 ms decision grid
WIDTH = 20480     # 1.28 seconds around each decision

def read_wav(path):
    pcm, sr = sf.read(path, dtype="int16")
    if sr != RATE or pcm.ndim != 1 or not len(pcm):
        raise ValueError(f"{path} must be a nonempty 16 kHz mono WAV")
    return pcm

def windows(pcm):
    """Tile the waveform in decision cells and center an overlapping crop at each cell."""
    starts = np.arange(0, len(pcm), STEP)
    centers = (starts + np.minimum(starts + STEP, len(pcm))) // 2
    padded = np.pad(pcm, WIDTH//2)
    crops = np.lib.stride_tricks.sliding_window_view(padded, WIDTH)
    energy = np.array([np.mean(np.square(pcm[i:i+STEP].astype(np.float32)/32768)) for i in starts])
    # Ignore quiet cells in the language score. They carry no transition evidence.
    active = energy > max(1.e-7, np.quantile(energy, .85)*.006)
    return centers, crops, active

def embeddings(model, crops):
    """Apply the official wrapper's log-Mel frontend; use the 1024-channel encoder output before CTC."""
    import librosa
    vectors = []
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(0, len(crops), 6):
            signal = crops[i:i+6].astype(np.float32)/32768
            mel = librosa.feature.melspectrogram(y=signal, sr=RATE, n_fft=512, win_length=400,
                       hop_length=160, n_mels=128, center=False, window="hann", power=2.0)
            logmel = np.log(mel + 2**-24).astype(np.float32)
            x = (logmel-logmel.mean(axis=-1, keepdims=True))/(logmel.std(axis=-1, keepdims=True)+1e-5)
            length = np.full(len(x),x.shape[-1],dtype=np.int64)
            hidden, sizes = model.encoder.run(None, {"audio_signal":x,"length":length})
            for h,n in zip(hidden,sizes,strict=True):
                h=h[:,:int(n)]
                center=h[:, h.shape[1]//3:(2*h.shape[1]+2)//3]
                vectors.append(np.concatenate((center.mean(axis=1),h.mean(axis=1))))
    return np.asarray(vectors,dtype=np.float32)

def acoustic_features(model, pcm, max_active=None):
    centers, crops, active = windows(pcm)
    if max_active is not None:
        idx = np.flatnonzero(active)
        if len(idx)>max_active:
            idx=idx[np.linspace(0,len(idx)-1,max_active).round().astype(int)]
        return embeddings(model,crops[centers[idx]])
    # Keep memory bounded when replaying long calls.
    blocks=[embeddings(model,crops[centers[i:i+24]]) for i in range(0,len(centers),24)]
    return np.concatenate(blocks),active

def decode_path(log_odds, active, initial, penalty, languages=LANGS, *, anchors=None):
    """Viterbi path with a symmetric transition cost; start in the user-selected language."""
    n=len(log_odds)
    if len(languages) != 2 or np.asarray(log_odds).ndim == 2:
        scores = np.asarray(log_odds, dtype=float)
        if scores.shape != (n, len(languages)) or not np.isfinite(scores).all():
            raise ValueError("Expected finite scores for every language")
        costs = np.asarray(penalty)
        if costs.ndim and costs.shape != (len(languages),len(languages)):
            raise ValueError("Transition costs must match the language inventory")
        if len(active) != n or np.any(costs < 0) or not np.isfinite(costs).all() or (initial is not None and initial not in languages):
            raise ValueError("Invalid routing configuration")
        # Relative logits, capped to limit single-window outliers; quiet cells
        # carry no evidence and may not introduce a transition.
        scores = np.clip(scores - scores.max(axis=1, keepdims=True), -10, 0) if n else scores
        prev = np.zeros(len(languages))
        if initial is not None:
            prev.fill(-np.inf)
            prev[languages.index(initial)] = 0
        back = np.empty((n, len(languages)), dtype=np.int8)
        for i, row in enumerate(scores):
            candidates = np.tile(prev[:, None], (1, len(languages))) - penalty
            np.fill_diagonal(candidates, prev)
            if not active[i]:
                candidates[:] = -np.inf
                np.fill_diagonal(candidates, prev)
            back[i] = candidates.argmax(axis=0)
            prev = candidates.max(axis=0) + (row if active[i] else 0)
            # Once independent, local evidence establishes a language here,
            # later audio can only refine the boundaries between anchors.
            if anchors and active[i] and i in anchors and prev.argmax() == anchors[i]:
                prev[np.arange(len(languages)) != anchors[i]] = -np.inf
        state = int(prev.argmax())
        path = np.empty(n, dtype=np.int8)
        for i in range(n-1, -1, -1):
            path[i], state = state, int(back[i, state])
        return path
    # Positive log odds favour Bengali. A cap limits the impact of isolated outliers.
    evidence=np.where(active,np.clip(log_odds,-5,5),0)
    prev=np.full(2,-np.inf)
    prev[LANGS.index(initial)]=0
    back=np.empty((n,2),np.int8)
    for i,value in enumerate(evidence):
        other=prev[::-1]-penalty if active[i] else np.full(2,-np.inf)
        take_other=other>prev
        back[i]=np.where(take_other,[1,0],[0,1])
        prev=np.maximum(prev,other)+np.array([-value/2,value/2])
    state=int(prev.argmax())
    path=np.empty(n,np.int8)
    for i in range(n-1,-1,-1):
        path[i]=state
        state=int(back[i,state])
    return path

def boundaries(path, initial, languages=LANGS):
    previous=languages.index(initial)
    changes=[]
    for i,state in enumerate(path):
        if state!=previous:
            changes.append((i*STEP,languages[previous],languages[state]))
            previous=state
    return changes

def score_features(features, probe):
    scores = features @ probe["coef"] + probe["bias"]
    if "legacy_coef" in probe:
        # Preserve the established Hindi/Bengali evidence and add an English
        # versus Indic gate from the newly fitted model.
        odds = np.clip(features @ probe["legacy_coef"] + probe["legacy_bias"], -5, 5)
        english = scores[...,2] - np.logaddexp(scores[...,0], scores[...,1])
        return np.stack((-odds/2, odds/2, english + np.logaddexp(-odds/2,odds/2)), axis=-1)
    return scores


def transition_cost(probe):
    if "english_penalty" not in probe:
        return float(probe["penalty"].item())
    cost = np.full((3,3),float(probe["english_penalty"].item()))
    cost[0,1] = cost[1,0] = float(probe["penalty"].item())
    np.fill_diagonal(cost,0)
    return cost

def predict(model, probe, path, initial):
    languages = tuple(probe["languages"].tolist()) if "languages" in probe else LANGS
    pcm=read_wav(path)
    x,active=acoustic_features(model,pcm)
    states=decode_path(score_features(x,probe),active,initial,transition_cost(probe),languages)
    changes=boundaries(states,initial,languages)
    events=[]
    boundaries_and_end=[*changes,(len(pcm),None,None)]
    left=0
    lang=initial
    for right,old,new in boundaries_and_end:
        if right>left:
            # Existing language-constrained SraVaani decoder. Never supply a reference boundary.
            text=model.transcribe(pcm[left:right].tobytes(),lang,
                        lead_in=pcm[max(0,left-3*RATE//2):left].tobytes() if left else b"")
            events.append({"type":"span","language":lang,"start_s":left/RATE,"end_s":right/RATE,"text":text})
        if new is not None:
            events.append({"type":"switch","from":old,"to":new,"boundary_s":right/RATE})
            lang=new
        left=right
    return {"file":str(path),"initial_language":initial,"duration_s":len(pcm)/RATE,"events":events}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",action="append",nargs=2,metavar=("hi|bn|en","WAV"),required=True)
    p.add_argument("--probe",type=Path,default=ROOT/"assets/probe-hi-bn-en.npz")
    p.add_argument("--json",type=Path)
    args=p.parse_args()
    model=SraVaani(ROOT/"models/sravaani_onnx")
    with np.load(args.probe,allow_pickle=False) as probe:
        languages = tuple(probe["languages"].tolist()) if "languages" in probe else LANGS
        if any(lang not in languages for lang,_ in args.input):
            p.error("Starting language must be one of " + ", ".join(languages))
        recordings=[predict(model,probe,Path(name),lang) for lang,name in args.input]
    output=json.dumps({"detector":"SraVaani acoustic linear probe (offline)","recordings":recordings},ensure_ascii=False,indent=2)
    if args.json:args.json.write_text(output,encoding="utf8")
    else:print(output)

if __name__=="__main__":main()
