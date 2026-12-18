"""Supplementary artifact hashes and final runtime-integrity verification."""
import importlib.metadata
import json
import subprocess
from datetime import datetime, timezone

from acquire import ROOT, DATA, sha


def main():
    frozen=json.loads((DATA/"runtime-freeze.json").read_text("utf8"))
    changed=[p for p,digest in frozen["source_hashes"].items() if sha(ROOT/p)!=digest]
    changed_models=[p for p,digest in frozen["model_hashes"].items() if sha(ROOT/p)!=digest]
    assert not changed and not changed_models,(changed,changed_models)
    assert sha(ROOT/"benchmarks/gold_eval/run.py")==frozen["inference_code_sha256"],"Inference harness changed since freeze"
    paths=[p for p in (ROOT/"models").rglob("*") if p.is_file()]
    paths += [p for p in (ROOT/"assets").rglob("*") if p.is_file()]
    artifacts={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in paths}
    packages={name:importlib.metadata.version(name) for name in ("numpy","scipy","soundfile","onnxruntime","faster-whisper","ctranslate2","rapidfuzz")}
    out=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),initial_frozen_sources_unchanged=True,
             initial_frozen_models_unchanged=True,all_artifacts=artifacts,packages=packages,
             note="All artifact hashes supplement the original pre-inference freeze, which omitted .data/.model and binary assets; do not mislabel their recording time.")
    dest=DATA/"artifact-integrity.json"
    if dest.exists():
        prior=json.loads(dest.read_text("utf8"))
        assert prior["all_artifacts"]==artifacts,"Artifact changed since supplementary hash recording"
        out["first_recorded_utc"]=prior.get("first_recorded_utc",prior["recorded_utc"])
    dest.write_text(json.dumps(out,indent=2)+"\n","utf8")
    print("Integrity verified:",len(frozen["source_hashes"]),"frozen sources,",len(artifacts),"model/assets files")


if __name__=="__main__":
    main()
