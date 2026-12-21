"""Scoring for independently labeled data only. All times in 16 kHz samples."""
import unicodedata
import numpy as np


def tokens(text):
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in unicodedata.normalize("NFC", text.casefold())).split()


def edits(ref, hyp):
    # DP cells: total, deletion, insertion, substitution. Deterministic ties.
    row = [(j, 0, j, 0) for j in range(len(hyp)+1)]
    for i, a in enumerate(ref, 1):
        prev, row = row, [(i, i, 0, 0)]
        for j,b in enumerate(hyp, 1):
            if a == b:
                row.append(prev[j-1])
                continue
            d, ins, sub = prev[j], row[-1], prev[j-1]
            row.append(min((d[0]+1,d[1]+1,d[2],d[3]),
                           (ins[0]+1,ins[1],ins[2]+1,ins[3]),
                           (sub[0]+1,sub[1],sub[2],sub[3]+1)))
    return row[-1]


def score(n, forwarded, detected, hypothesis, labels):
    def mask(intervals):
        result = np.zeros(n, bool)
        for a,b in intervals:
            if not 0 <= a < b <= n:
                raise ValueError("Out-of-range annotation")
            result[a:b] = True
        return result

    def ratio(a,b):
        return float(a/b) if b else None

    out = {}
    kept = mask(forwarded)
    vad = mask(detected)
    if "caller" in labels:
        caller = mask(labels["caller"])
        out["retention"] = ratio((caller & kept).sum(), caller.sum())
        out["vad_miss"] = ratio((caller & ~vad).sum(), caller.sum())
        if labels.get("short_reply") and caller.any():
            out["short_complete"] = bool(kept[caller].all())
    if "any_speech" in labels:
        quiet = ~mask(labels["any_speech"])
        out["non_speech_fp"] = ratio((quiet & vad).sum(), quiet.sum())
    if labels.get("words"):
        for name, index in (("first",0), ("last",-1)):
            word = mask([labels["words"][index]])
            out[name] = bool(kept[word].all())
    if "reference" in labels:
        ref, hyp = tokens(labels["reference"]), tokens(hypothesis)
        out.update(zip(("wer","deletion","insertion","substitution"),
                       [ratio(v,len(ref)) for v in edits(ref,hyp)]))
        chars = "".join(ref)
        out["cer"] = ratio(edits(chars, "".join(hyp))[0],len(chars))
    return out
