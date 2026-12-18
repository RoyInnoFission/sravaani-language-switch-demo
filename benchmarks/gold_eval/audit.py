"""Record the scope of the local prior-use search, without collecting private audio."""
from datetime import datetime, timezone
import json
import re
import subprocess

from acquire import ROOT, DATA, sha


def main():
    pattern = r"notsofar|openslr[^\r\n]{0,15}104|slr104|MUCS.?2021"
    command = ["rg", "-l", "-i", "--hidden", "--no-ignore", "--glob", "*.json", "--glob", "*.jsonl",
               "--glob", "*.py", "--glob", "*.md", "--glob", "*.csv",
               "-g", "!**/gold_eval/**", "-g", "!**/gold-eval-2026-12-18/**",
               pattern, ".local-demo", "docs", "benchmarks", "../outputs", "../output", "../tmp"]
    result = subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    assert result.returncode in (0,1),result.stderr
    source_matches = result.stdout.splitlines()
    by_family = {name:[] for name in ("NOTSOFAR","OpenSLR104")}
    prior_meetings = set()
    for name in source_matches:
        path = ROOT / name
        content = path.read_text("utf8",errors="replace")
        if re.search("notsofar",content,re.I):
            by_family["NOTSOFAR"].append(name)
        if re.search(r"openslr[^\r\n]{0,15}104|slr104|MUCS.?2021",content,re.I):
            by_family["OpenSLR104"].append(name)
        if "manifest" in path.name:
            prior_meetings.update(re.findall(r"MTG_[0-9]+",content))
    selected = json.loads((DATA/"selection.json").read_text("utf8"))["meetings"]
    old = subprocess.run(["rg","-l","-i","--hidden","--no-ignore","-g","*.json","-g","*.py","-g","*.md",
                          "-g","!**/gold-eval-2026-12-18/**",r"ES2004a|IS1009a|EN2002b|TS3003a",
                          ".local-demo","docs","../outputs","../output","../tmp"],cwd=ROOT,text=True,capture_output=True)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),new_source_name_matches=source_matches,
                  family_matches=by_family,prior_NOTSOFAR_manifest_ids=sorted(prior_meetings),
                  selected_NOTSOFAR_manifest_overlap=sorted(set(selected)&prior_meetings),
                  audit_command=command,excluded_AMI_prior_record_matches=old.stdout.splitlines(),
                  limitations=["Search covers this checkout and the parent workspace outputs/output/tmp scripts, reports and manifests, not all historical devices or deleted files.",
                               "This does not establish upstream acoustic/Whisper/speaker model pretraining novelty.",
                               "Source-name search is not a comprehensive audio fingerprint or speaker identity audit."],
                  manifest_hashes={p.name:sha(p) for p in DATA.glob("cases-*.json")})
    (DATA/"prior-use-audit.json").write_text(json.dumps(report,indent=2)+"\n","utf8")
    print(json.dumps(dict(new_source_matches=len(source_matches),AMI_matches=len(report["excluded_AMI_prior_record_matches"]))))


if __name__ == "__main__":
    main()
