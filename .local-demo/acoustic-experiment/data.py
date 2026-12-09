"""Fetch a speaker-disjoint reading set from the public Kathbath releases."""
from pathlib import Path
import hashlib
import io
import json
import random
import struct
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
import requests
import soundfile as sf

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "multispeaker-holdout"
AUDIO = HERE / "audio"
ZIP = "https://indicwhisper.objectstore.e2enetworks.net/vistaar/kathbath.zip"
MIXED = {
    "bengali": ["844424930785976-219-f", "844424930792645-188-m", "844424932339724-1174-m",
                "844424931233748-278-m", "844424930554286-502-m"],
    "hindi": ["844424931064260-481-f", "844424933470786-934-m"],
}
EXCLUDED = {"384","647","725","834"} | {s.split("-")[1] for group in MIXED.values() for s in group}

def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")

def read(name):
    return json.loads((HERE / name).read_bytes())

def source_text(lang, split):
    f = OLD / f"{lang}-{split}-transcription_n2w.txt"
    return {Path(k).stem:t for k,t in (line.split("\t",1) for line in f.read_text(encoding="utf8").splitlines())}

def store_audio(stem, data):
    with av.open(io.BytesIO(data)) as container:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        chunks = [f.to_ndarray().reshape(-1) for frame in container.decode(audio=0) for f in resampler.resample(frame)]
        chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    AUDIO.mkdir(exist_ok=True)
    sf.write(AUDIO / (stem+".wav"), np.concatenate(chunks), 16000, subtype="PCM_16")

def get_range(url, start, size):
    end = start+size-1
    for attempt in range(3):
        try:
            resp=requests.get(url, params={"block":f"{start}-{end}"}, headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},timeout=(12,80))
            resp.raise_for_status()
            if resp.status_code != 206 or len(resp.content)!=size or not resp.headers.get("Content-Range","").startswith(f"bytes {start}-{end}/"):
                raise IOError("Unexpected byte range")
            return resp.content
        except (requests.RequestException, IOError):
            if attempt==2:raise

def zip_clip(stem, indexed):
    if (AUDIO/(stem+".wav")).exists():return
    v=indexed[stem]
    raw=get_range(ZIP,v["offset"],v["csize"]+512)
    assert raw[:4]==b"PK\x03\x04" and v["method"]==8
    name_len,extra_len=struct.unpack_from("<HH",raw,26)
    assert raw[30:30+name_len].decode()==v["file"]
    at=30+name_len+extra_len
    audio=zlib.decompress(raw[at:at+v["csize"]],-15)
    assert zlib.crc32(audio)==v["crc"] and len(audio)==v["size"]
    store_audio(stem,audio)

def prepare_train():
    indexed=read("zip-index.json")
    rng=random.Random(73051)
    result=[]
    for lang,code in [("hindi","hi"),("bengali","bn")]:
        grouped=defaultdict(list)
        for split in ("test","test_known"):
            for stem,txt in source_text(lang,split).items():
                speaker=stem.split("-")[1]
                if stem in indexed and speaker not in EXCLUDED and 6<=len(txt.split())<=19:
                    grouped[speaker].append((stem,txt))
        available=sorted(k for k in grouped if len(grouped[k])>=5)
        speakers=rng.sample(available,18)
        for speaker in speakers:
            for stem,txt in rng.sample(grouped[speaker],5):
                result.append({"id":stem,"speaker":speaker,"lang":code,"text":txt})
    save("train.json",result)
    ids=[r["id"] for r in result]+[MIXED["bengali"][-1],"844424930935308-502-m","844424930554246-502-m"]
    with ThreadPoolExecutor(max_workers=9) as pool:
        list(pool.map(lambda s:zip_clip(s,indexed),ids))
    print("Prepared",len(result),"training clips from",len({r["speaker"] for r in result}),"speakers",flush=True)

if __name__=="__main__":
    if "--from-manifest" in sys.argv:
        index = read("train-archive-index.json")
        stems = [row["id"] for row in read("train.json")]
        if set(index) != set(stems):
            raise ValueError("Training manifest and archive index differ")
        with ThreadPoolExecutor(max_workers=9) as pool:
            list(pool.map(lambda stem: zip_clip(stem, index), stems))
    else:
        prepare_train()
