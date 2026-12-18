"""Freeze audio cases and their independent corpus references before inference."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from acquire import DATA, ROOT, sha

RATE = 16000


def norm(text):
    text = re.sub(r"<[^>]*>", " ", text)
    text = unicodedata.normalize("NFC", text).casefold()
    text = text.replace("'", "").replace("’", "").replace("\u200c", "").replace("\u200d", "")
    return " ".join("".join(" " if unicodedata.category(c)[0] in ("P", "S") else c
                            for c in text).split())


def load(path):
    return json.loads(Path(path).read_text("utf8"))


def pcm(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != RATE:
        from math import gcd
        g = gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g)
    return np.clip(x * 32768, -32768, 32767).astype("<i2")


def main():
    out = DATA / "cases"
    out.mkdir(exist_ok=True)
    cases = []
    groups = []
    selection = load(DATA / "selection.json")
    metadata = []
    def add(id, x, task, reference="", language="en", group=None, **extra):
        assert not any(row["id"] == id for row in cases), id
        path = out / (id + ".wav")
        x = np.asarray(x, dtype="<i2")
        sf.write(path, x, RATE, subtype="PCM_16")
        row = dict(id=id, task=task, language=language, group=group or id,
                   audio=path.relative_to(DATA).as_posix(), seconds=len(x) / RATE,
                   pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(), reference=reference,
                   reference_word_count=len(norm(reference).split()), **extra)
        cases.append(row)
        return row

    for mid in selection["meetings"]:
        directory = DATA / "notsofar" / mid
        rows = load(directory / "gt_transcription.json")
        meta = load(directory / "gt_meeting_metadata.json")
        metadata.append(meta)
        x = pcm(directory / "sc_meetup_0/ch0.wav")
        segments = [dict(row, index=i) for i, row in enumerate(rows) if norm(row["text"])]
        segments.sort(key=lambda row: (row["start_time"], row["end_time"], row["speaker_id"]))
        words = sorted([dict(text=token, start=float(start), end=float(end), speaker=row["speaker_id"])
                        for row in segments for text, start, end in row.get("word_timing", [])
                        for token in norm(text).split()], key=lambda row: (row["start"], row["end"], row["speaker"]))
        add(mid + "-continuous", x, "conversation", " ".join(row["text"] for row in segments),
            group=mid, reference_segments=segments, reference_words=words,
            scope="all speakers; ordinary chronological WER is order-sensitive during overlap",
            conditions=meta.get("Hashtags"))
        def solo(row):
            return not any(other["speaker_id"] != row["speaker_id"] and
                           other["start_time"] < row["end_time"] and other["end_time"] > row["start_time"]
                           for other in segments)
        def take(row, **kwargs):
            left = max(0., row["start_time"] - .12)
            right = min(len(x) / RATE, row["end_time"] + .12)
            # Do not include neighbouring speakers in the padding.
            for other in segments:
                if other["speaker_id"] == row["speaker_id"]:
                    continue
                if left < other["end_time"] <= row["start_time"]:
                    left = max(left, other["end_time"])
                if row["end_time"] <= other["start_time"] < right:
                    right = min(right, other["start_time"])
            y = x[round(left * RATE):round(right * RATE)]
            return y, dict(source_meeting=mid, source_start_s=left, source_end_s=right,
                           speaker=row["speaker_id"], gold_speech_end_s=row["end_time"] - left,
                           source_segment=row["index"], **kwargs)
        clean = [row for row in segments if solo(row) and 2 <= row["end_time"] - row["start_time"] <= 8
                 and len(norm(row["text"]).split()) >= 4
                 and not any(tag in row["text"] for tag in ("<UNKNOWN", "<ISSUE"))]
        # Deterministic fixed ranking, independent of predictions.
        ranked = sorted(clean, key=lambda row: hashlib.sha256(f"20261218:{mid}:{row['index']}".encode()).digest())
        for i, row in enumerate(ranked[:16]):
            y, details = take(row)
            add(f"{mid}-solo-{i:02}", y, "recognition", row["text"], group=mid,
                natural_nonoverlap=True, **details)
        caller_clean = [row for row in segments if solo(row) and 1 <= row["end_time"] - row["start_time"] <= 12
                        and len(norm(row["text"]).split()) >= 3
                        and not any(tag in row["text"] for tag in ("<UNKNOWN", "<ISSUE"))]
        speakers = sorted(sp for sp in {row["speaker_id"] for row in segments}
                          if sum(row["speaker_id"] == sp for row in caller_clean) >= 5)
        for sp in speakers[:2]:
            eligible = []
            intervals = []
            for row in sorted([row for row in caller_clean if row["speaker_id"] == sp],key=lambda row:row["start_time"]):
                _,d = take(row)
                a,b = d["source_start_s"],d["source_end_s"]
                if not any(a<right and b>left for left,right in intervals):
                    eligible.append(row)
                    intervals.append((a,b))
            if len(eligible)<5:
                continue
            def unexposed(row):
                _,d=take(row)
                return not any(d["source_start_s"]<right and d["source_end_s"]>left
                               for left,right in intervals[:2])
            session = f"{mid}-{sp}"
            group_cases = []
            def probe(row, kind, sequence):
                y, details = take(row)
                c = add(f"{session}-{kind}-{sequence:02}", y, "caller", row["text"], group=mid,
                        caller_session=session, target_speaker=sp, kind=kind, **details)
                group_cases.append(c["id"])
            for i, row in enumerate(eligible[:2]):
                probe(row, "enroll", i)
            for i, row in enumerate(eligible[2:5]):
                probe(row, "genuine", i)
            brief = [row for row in segments if row["speaker_id"] == sp and solo(row)
                     and .44 <= row["end_time"] - row["start_time"] < 1.5
                     and row["index"] not in {p["index"] for p in eligible[:5]}
                     and unexposed(row)
                     and norm(row["text"]) and "<UNKNOWN" not in row["text"]]
            for i, row in enumerate(brief[:2]):
                probe(row, "brief", i)
            other = [row for row in caller_clean if row["speaker_id"] != sp and unexposed(row)]
            for i, row in enumerate(other[:4]):
                probe(row, "other", i)
            overlapped = [row for row in segments if row["speaker_id"] == sp
                          and 2 <= row["end_time"] - row["start_time"] <= 8 and not solo(row)
                          and len(norm(row["text"]).split()) >= 3 and "<UNKNOWN" not in row["text"]]
            overlapped = [row for row in overlapped if unexposed(row)]
            for i, row in enumerate(overlapped[:2]):
                left, right = row["start_time"], row["end_time"]
                y = x[round(left * RATE):round(right * RATE)]
                competing = [w for w in words if w["speaker"] != sp and w["start"] < right and w["end"] > left]
                c = add(f"{session}-overlap-{i:02}", y, "caller", row["text"], group=mid,
                        caller_session=session, target_speaker=sp, speaker=sp, kind="overlap",
                        source_meeting=mid, source_start_s=left, source_end_s=right,
                        gold_speech_end_s=right - left,
                        competing_reference=" ".join(w["text"] for w in competing))
                group_cases.append(c["id"])
            # Simulated playback is a flag-based control, not a physical bot interruption.
            for row, kind in [(eligible[2], "genuine_playback"), *([(other[0], "other_playback")] if other else [])]:
                probe(row, kind, 0)
            groups.append({"id": session, "meeting": mid, "target_speaker": sp, "cases": group_cases})

        pauses = []
        for row in ranked:
            lexical = [(text, float(start), float(end)) for text, start, end in row.get("word_timing", []) if norm(text)]
            gaps = [(lexical[i - 1][2], lexical[i][1]) for i in range(1, len(lexical))
                    if .35 <= lexical[i][1] - lexical[i - 1][2] <= 1.7]
            if gaps:
                pauses.append((row, gaps))
        for i, (row, gaps) in enumerate(pauses[:3]):
            y, details = take(row)
            add(f"{mid}-natural-pause-{i:02}", y, "pause", row["text"], group=mid,
                protected_gaps=[[a - details["source_start_s"], b - details["source_start_s"]] for a, b in gaps],
                pause_origin="internal annotated word gap within one reference segment", **details)
        if ranked:
            row = ranked[0]
            y, details = take(row)
            lexical = [(text, float(start), float(end)) for text, start, end in row.get("word_timing", []) if norm(text)]
            if len(lexical) >= 4:
                boundary = (lexical[len(lexical) // 2 - 1][2] + lexical[len(lexical) // 2][1]) / 2
                split = round((boundary - details["source_start_s"]) * RATE)
                for gap in (.7, 1.3):
                    mixed = np.r_[y[:split], np.zeros(round(gap * RATE), dtype="<i2"), y[split:]]
                    d = {**details, "gold_speech_end_s": details["gold_speech_end_s"] + gap}
                    add(f"{mid}-inserted-pause-{gap}", mixed, "pause", row["text"], group=mid,
                        protected_gaps=[[split / RATE, split / RATE + gap]],
                        pause_origin="constructed silence inside an annotated utterance", **d)

    # Noise controls and paired mixtures use the same source utterances.
    noises = [(path.stem.lower(), pcm(path)) for path in sorted((DATA / "noise/demand").glob("*.wav"))]
    for name, noise in noises:
        for i in range(3):
            start = (10 + 30 * i) * RATE
            add(f"noise-{name}-{i}", noise[start:start + 5 * RATE], "noise_only", language="none",
                group=name, kind=name, no_caller=True)
        paired = [next(c for c in cases if c["task"] == "recognition" and c["group"] == mid)
                  for mid in selection["meetings"]]
        for i, clean in enumerate(paired):
            speech = pcm(DATA / clean["audio"]).astype(float)
            background = np.resize(noise[10 * RATE:40 * RATE].astype(float), len(speech))
            for snr in (0, 10):
                a = max(1., np.sqrt(np.mean(speech ** 2)))
                b = max(1., np.sqrt(np.mean(background ** 2)))
                scaled = background * a / b / 10 ** (snr / 20)
                mixed = speech + scaled
                peak_scale = min(1., 30000 / max(1., np.max(np.abs(mixed))))
                add(f"mix-{name}-{i}-{snr}dB", np.rint(mixed * peak_scale).astype("<i2"), "noise_mix",
                    clean["reference"], group=clean["group"], kind=name, snr_db=snr,
                    clean_case=clean["id"], peak_scale=peak_scale,
                    gold_speech_end_s=clean["gold_speech_end_s"])

    # Predeclared no-caller controls after each designated enrollment session.
    # These are added before either caller arm is run; no prediction selects them.
    controls = [c for c in list(cases) if c["task"] == "noise_only"]
    for session in groups:
        for control in controls:
            c = add(f"{session['id']}-{control['id']}",pcm(DATA/control["audio"]),"caller",language="none",
                    group=session["meeting"],caller_session=session["id"],target_speaker=session["target_speaker"],
                    kind="noise_only",noise_source=control["kind"],no_caller=True)
            session["cases"].append(c["id"])

    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "cases": cases,
                "caller_sessions": groups, "meeting_metadata": metadata,
                "slr104_pending": True, "normalization": "NFC, casefold, punctuation/symbol separators, strip apostrophes and joiners",
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    (DATA / "cases-notsofar.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(json.dumps({"cases": len(cases), "caller_sessions": len(groups),
                      "meetings": len(metadata), "task_counts": {task: sum(c["task"] == task for c in cases)
                      for task in sorted({c["task"] for c in cases})}}, indent=2))


if __name__ == "__main__":
    main()
