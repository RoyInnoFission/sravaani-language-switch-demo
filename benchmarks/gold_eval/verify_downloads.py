"""Compare downloaded bytes with publisher checksums when available."""
import hashlib
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acquire import DATA, PREFIX, NOTSOFAR_REV, api, read_url, sha


def md5(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"md5").hexdigest()


def main():
    result={"checks":[]}
    with gzip.open(DATA/"slr104/subtask2_blindtest_wReadme.tar.gz","rb") as stream:
        while stream.read(4*1024*1024):
            pass
    result["slr104_gzip_crc_verified"]=True
    record=api("https://zenodo.org/api/records/1227121")
    for file in json.loads((DATA/"noise-downloads.json").read_text())["files"]:
        remote=next(f for f in record["files"] if f["key"]==Path(file["path"]).name)
        expected=remote["checksum"]
        assert expected.startswith("md5:")
        actual="md5:"+md5(DATA/file["path"])
        assert expected==actual,(file["path"],expected,actual)
        result["checks"].append(dict(path=file["path"],publisher_checksum=expected,matched=True))
    try:
        checksums=read_url("https://openslr.trmal.net/resources/104/md5sum.txt").decode()
        matches=[line.split()[0] for line in checksums.splitlines() if "subtask2_blindtest_wReadme.tar.gz" in line]
        if len(matches)!=1:
            raise ValueError("No unique blind-test checksum")
        expected=matches[0]
        actual=md5(DATA/"slr104/subtask2_blindtest_wReadme.tar.gz")
        assert expected==actual,(expected,actual)
        result["checks"].append(dict(path="slr104/subtask2_blindtest_wReadme.tar.gz",publisher_checksum="md5:"+expected,matched=True))
    except (OSError,ValueError) as error:
        result["slr104_publisher_checksum_unavailable"]=str(error)
    downloads=json.loads((DATA/"notsofar-downloads.json").read_text())["files"]
    parents=sorted({str(Path(f["path"]).parent).replace('\\','/') for f in downloads if f["path"].endswith(".wav")})
    def check_parent(parent):
        _,meeting,device=parent.split("/")
        url=f"https://huggingface.co/api/datasets/microsoft/NOTSOFAR/tree/{NOTSOFAR_REV}/{PREFIX}/{meeting}/{device}"
        rows=api(url)
        checked=[]
        for row in rows:
            lfs=row.get("lfs") or {}
            expected=lfs.get("oid")
            rel=parent+"/"+Path(row["path"]).name
            path=DATA/rel
            if expected and path.is_file():
                assert sha(path)==expected,(rel,"LFS checksum mismatch")
                checked.append(dict(path=rel,publisher_checksum="sha256:"+expected,matched=True))
        return checked
    with ThreadPoolExecutor(max_workers=4) as pool:
        for checked in pool.map(check_parent,parents):
            result["checks"].extend(checked)
    (DATA/"publisher-checksums.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    print("Publisher checksum matches:",len(result["checks"]))


if __name__=="__main__":
    main()
