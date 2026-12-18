"""Freeze 100 code-switched gold segments per language before their inference."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from acquire import DATA, sha
from prepare import norm, pcm


def main():
    base = DATA / "slr104/extracted/subtask2_blindtest_wReadme"
    assert (DATA / "slr104-downloads.json").exists(), "Complete, checksum and unpack archive first"
    cases = []
    provenance = {}
    for folder, lang in (("bengali", "bn"), ("hindi", "hi")):
        directory = base / folder
        labels = directory / "files"
        references = {}
        for line in (labels / "text").read_text("utf8").splitlines():
            parts = line.split(maxsplit=1)
            if parts:
                references[parts[0]] = parts[1] if len(parts) == 2 else ""
        eligible = defaultdict(list)
        for line in (labels / "segments").read_text("utf8").splitlines():
            uid, recording, start, end = line.split()
            start, end = float(start), float(end)
            if uid in references and 2 <= end-start <= 15 and len(norm(references[uid]).split()) >= 3:
                eligible[recording].append(dict(uid=uid,recording=recording,start=start,end=end,reference=references[uid]))
        for rows in eligible.values():
            rows.sort(key=lambda row:hashlib.sha256(f"20261218:{lang}:{row['uid']}".encode()).digest())
        # Round robin guarantees breadth over source recordings, with no prediction-based selection.
        order = sorted(eligible, key=lambda r:hashlib.sha256(f"20261218:{lang}:{r}".encode()).digest())
        chosen = []
        depth = 0
        while len(chosen) < 100:
            before = len(chosen)
            for recording in order:
                if depth < len(eligible[recording]):
                    chosen.append(eligible[recording][depth])
                    if len(chosen) == 100:
                        break
            if len(chosen) == before:
                raise ValueError("Insufficient reference segments")
            depth += 1
        cache = {}
        for row in chosen:
            rec = row["recording"]
            if rec not in cache:
                cache[rec] = pcm(directory / (rec + ".wav"))
            x = cache[rec][round(row["start"]*16000):round(row["end"]*16000)]
            assert len(x) == round((row["end"]-row["start"])*16000)
            id = f"slr104-{lang}-{row['uid']}"
            path = DATA / "cases" / (id + ".wav")
            sf.write(path,x,16000,subtype="PCM_16")
            cases.append(dict(id=id,task="recognition",language=lang,group=rec,
                              audio=path.relative_to(DATA).as_posix(),seconds=len(x)/16000,
                              pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),reference=row["reference"],
                              reference_word_count=len(norm(row["reference"]).split()),
                              source_start_s=row["start"],source_end_s=row["end"],
                              source_recording=rec,source_utterance=row["uid"],
                              scope="human-transcribed code-switched tutorial segment; no semantic EOT gold"))
        provenance[lang] = dict(eligible_segments=sum(map(len,eligible.values())), selected=100,
                                source_recordings=len({row["recording"] for row in chosen}),
                                label_hashes={f:sha(labels/f) for f in ("text","segments","utt2spk","wav.scp")})
    out = dict(created_utc=datetime.now(timezone.utc).isoformat(),cases=cases,provenance=provenance,
               selection="100 per language, 2–15 sec, >=3 words, SHA256-ranked round robin over recordings, seed 20261218")
    (DATA / "cases-slr104.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n","utf8")
    print(json.dumps(provenance,indent=2))


if __name__ == "__main__":
    main()
