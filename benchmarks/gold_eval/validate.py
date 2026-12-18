"""Check actual waveform bytes, references and enrollment/test separation."""
import hashlib
import json

import soundfile as sf

from acquire import DATA,sha
from prepare import norm


def main():
    manifests=[json.loads((DATA/f"cases-{n}.json").read_text("utf8")) for n in ("notsofar","slr104")]
    cases=[c for m in manifests for c in m["cases"]]
    assert len({c["id"] for c in cases})==len(cases)
    for c in cases:
        x,rate=sf.read(DATA/c["audio"],dtype="int16")
        assert rate==16000 and x.ndim==1 and len(x)>0,c["id"]
        assert abs(len(x)/rate-c["seconds"])<1e-8,c["id"]
        assert hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()==c["pcm_sha256"],c["id"]
        assert len(norm(c["reference"]).split())==c["reference_word_count"],c["id"]
    for session in manifests[0]["caller_sessions"]:
        rows=[c for c in cases if c.get("caller_session")==session["id"]]
        enrollment=[c for c in rows if c["kind"]=="enroll"]
        assert len(enrollment)==2
        intervals=[(c["source_start_s"],c["source_end_s"]) for c in enrollment]
        for c in rows:
            if c["kind"] in ("genuine","brief","other","overlap","genuine_playback","other_playback"):
                assert not any(c["source_start_s"]<b and c["source_end_s"]>a for a,b in intervals),c["id"]
    out=dict(cases=len(cases),all_pcm_hashes_match=True,all_reference_word_counts_match=True,
             caller_sessions=len(manifests[0]["caller_sessions"]),enrollment_and_test_intervals_disjoint=True,
             manifest_hashes={f"cases-{n}.json":sha(DATA/f"cases-{n}.json") for n in ("notsofar","slr104")})
    (DATA/"manifest-validation.json").write_text(json.dumps(out,indent=2)+"\n","utf8")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
