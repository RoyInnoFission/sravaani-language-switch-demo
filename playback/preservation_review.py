"""Review-only decisions shared with the offline paired report."""

MIN_EVIDENCE=7040  # 440 ms at 16 kHz


def review_status(arm,check):
    """I4 changes review priority only. Also usable on saved scalar traces."""
    status=check.get("status","")
    if arm=="I4" and status.startswith("quarantine"):
        eligible=sum(b-a>=MIN_EVIDENCE for a,b in check["activity"])
        if eligible<2:
            return "review · insufficient repeated conflict"
    return status
