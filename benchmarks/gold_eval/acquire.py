"""Download pinned public evaluation data; never alter runtime model weights."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / ".local-demo/gold-eval-2026-12-18"
NOTSOFAR_REV = "ba8fd0f034ce185fe4d24f47e53b4b8194795f07"
MEETINGS = ("MTG_32000", "MTG_32006", "MTG_32183", "MTG_32022")
PREFIX = "benchmark-datasets/eval_set/240825.1_eval_full_with_GT/MTG"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "SraVaani-gold-evaluation/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def api(url):
    return json.loads(read_url(url))


def download(url, dest, expected=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected is None or dest.stat().st_size == expected):
        return {"url": url, "path": dest.relative_to(DATA).as_posix(),
                "bytes": dest.stat().st_size, "sha256": sha(dest)}
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(4):
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "SraVaani-gold-evaluation/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                resume = offset and response.status == 206
                count = offset if resume else 0
                last = time.monotonic()
                with part.open("ab" if resume else "wb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                        count += len(block)
                        if time.monotonic() - last > 20:
                            print(f"download {dest.name}: {count / 1e6:.1f} MB", flush=True)
                            last = time.monotonic()
            if expected is not None and part.stat().st_size != expected:
                raise ValueError(f"Wrong size for {dest.name}")
            part.replace(dest)
            print(f"complete {dest.name}: {dest.stat().st_size / 1e6:.1f} MB", flush=True)
            return {"url": url, "path": dest.relative_to(DATA).as_posix(),
                    "bytes": dest.stat().st_size, "sha256": sha(dest)}
        except Exception as error:
            print(f"download attempt {attempt + 1}: {dest.name}: {error}", flush=True)
            if attempt == 3:
                raise
            time.sleep(2)


def save(name, value):
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


def hf_url(repo, revision, path):
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def hf_tree(repo, revision, path):
    return api(f"https://huggingface.co/api/datasets/{repo}/tree/{revision}/{path}")


def notsofar():
    repo = "microsoft/NOTSOFAR"
    ledger = []
    selected = DATA / "selection.json"
    meetings = json.loads(selected.read_text("utf8"))["meetings"] if selected.exists() else MEETINGS
    for meeting in meetings:
        stem = f"{PREFIX}/{meeting}"
        target = DATA / "notsofar" / meeting
        for name in ("gt_transcription.json", "gt_meeting_metadata.json", "devices.json"):
            ledger.append(download(hf_url(repo, NOTSOFAR_REV, stem + "/" + name), target / name))
        # One actual distant single-channel device, not a mixture made by this evaluator.
        for folder in ("sc_meetup_0", "close_talk"):
            entries = hf_tree(repo, NOTSOFAR_REV, stem + "/" + folder)
            for item in entries:
                if item["type"] == "file" and item["path"].endswith((".wav", ".json")):
                    ledger.append(download(hf_url(repo, NOTSOFAR_REV, item["path"]),
                                           target / folder / Path(item["path"]).name, item["size"]))
        save("notsofar-downloads.json", {"dataset": repo, "revision": NOTSOFAR_REV,
                                       "license": "CC BY 4.0", "files": ledger})


def selection():
    """Select conditions using publisher metadata only, before any ASR predictions."""
    repo = "microsoft/NOTSOFAR"
    entries = hf_tree(repo, NOTSOFAR_REV, PREFIX)
    names = sorted(Path(item["path"]).name for item in entries if item["type"] == "directory")
    def fetch(meeting):
        name = f"{PREFIX}/{meeting}/gt_meeting_metadata.json"
        return api(hf_url(repo, NOTSOFAR_REV, name))
    with ThreadPoolExecutor(max_workers=4) as pool:
        metadata = list(pool.map(fetch, names))
    save("notsofar-metadata-index.json", metadata)
    rules = ("#NaturalMeeting", "#DebateOverlaps", "#Music", "#TransientNoise=high")
    chosen = []
    for rule in rules:
        candidates = [row for row in metadata if rule in row.get("Hashtags", "")
                      and row["meeting_id"] not in chosen]
        if not candidates:
            raise ValueError(f"No metadata category {rule}")
        chosen.append(candidates[0]["meeting_id"])
    save("selection.json", {"meetings": chosen, "rules": list(rules),
                            "source": "First lexicographic meeting in each publisher-labelled condition; no predictions used",
                            "metadata": [row for row in metadata if row["meeting_id"] in chosen]})
    print(json.dumps({"selected": chosen, "conditions": rules}), flush=True)


def slr():
    ledger = []
    name = "subtask2_blindtest_wReadme.tar.gz"
    url = "https://openslr.trmal.net/resources/104/" + name
    archive = DATA / "slr104" / name
    ledger.append(download(url, archive))
    target = DATA / "slr104/extracted"
    target.mkdir(exist_ok=True)
    count = 0
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            if not member.isfile():
                continue
            dest = (target / member.name).resolve()
            if not dest.is_relative_to(target.resolve()):
                raise ValueError("Unsafe archive path")
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.extractfile(member) as incoming, dest.open("wb") as out:
                    while block := incoming.read(1024 * 1024):
                        out.write(block)
            count += 1
    save("slr104-downloads.json", {"dataset": "OpenSLR 104 / MUCS 2021 blind test",
                                  "license": "CC BY-SA 4.0", "files": ledger,
                                  "extracted_files": count})
    print(f"SLR104 extracted {count} files", flush=True)


def noise():
    ledger = []
    # Music is tested in NOTSOFAR's genuinely recorded, publisher-labelled #Music meeting.
    record = api("https://zenodo.org/api/records/1227121")
    for name in ("DLIVING_16k.zip", "PCAFETER_16k.zip", "STRAFFIC_16k.zip"):
        item = next(f for f in record["files"] if f["key"] == name)
        archive = DATA / "noise/demand" / name
        ledger.append(download(item["links"]["self"], archive, item["size"]))
        with zipfile.ZipFile(archive) as source:
            files = sorted(p for p in source.namelist() if p.lower().endswith("ch01.wav"))
            if len(files) != 1:
                raise ValueError(f"Expected one channel 1 recording in {name}: {files}")
            dest = archive.parent / (name.split("_")[0] + ".wav")
            with source.open(files[0]) as incoming, dest.open("wb") as out:
                while block := incoming.read(1024 * 1024):
                    out.write(block)
    save("noise-downloads.json", {"demand_source": "https://zenodo.org/records/1227121",
                                 "license": "CC BY 4.0",
                                 "files": ledger})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("selection", "notsofar", "slr", "noise"))
    args = parser.parse_args()
    globals()[args.source]()
