"""Local descriptive report. No inferred identities, fitted thresholds or naive trial CIs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

FOLDER = Path(".local-demo/phase2b")
DURATIONS = (200,300,500,650,800,1000,1500,2000,3000)


def outcomes(rows):
    usable = [r for r in rows if r["eligible"]]
    false = sum(r["passed"]!=(r["kind"]=="same") for r in usable)
    return f"{false}/{len(usable)}" if usable else "—"


def fmt(x):
    return f"{x:.3f}"


def distribution(rows,col):
    values = [r[col] for r in rows]
    if not values:
        return "—"
    return f"{fmt(median(values))} [{fmt(min(values))}, {fmt(max(values))}]"


def macro(rows,key):
    groups = defaultdict(list)
    for r in rows:
        groups[r["refs"][0].split("-")[0]].append(r[key])
    return fmt(median(median(v) for v in groups.values())) if groups else "—"


def summary(data):
    lines = ["# Private Phase 2B · Speaker diagnostics",""]
    def write(s=""):
        lines.append(s)

    def table(columns):
        write("| "+" | ".join(columns)+" |")
        write("|"+"---|"*len(columns))

    def row(*values):
        write("| "+" | ".join(map(str,values))+" |")

    def split(rows):
        return tuple([r for r in rows if r["kind"]==k] for k in ("same","different"))

    def scores(rows):
        if not rows:
            return "—"
        return " / ".join(fmt(median(r[k] for r in rows)) for k in "ABCD")

    write(f'{data["clips"]} confirmed patient recordings from {data["groups"]} reviewed groups. '
          f'{data["controls"]} explicit different-speaker comparisons. These groups may share people.')
    write()
    write("## Individual independent encoders and centered cosine")
    write("All distinct reviewed within-group recording pairs and explicitly supported different-voice pairs. Median [minimum, maximum].")
    write()
    table(["Statistic","Same patient","Different speaker"])
    a,b = split(data["pairs"])
    row("Pairs",len(a),len(b))
    for key,label in [("A","ECAPA raw"),("B","WeSpeaker raw"),("ec_center","ECAPA centered"),
                      ("we_center","WeSpeaker centered"),("C","40:60 centered joint")]:
        row(label,distribution(a,key),distribution(b,key))
    write()
    write("## Matched natural probes")
    natural = [r for r in data["trials"] if not r["crop_ms"]]
    pos,neg = split(natural)
    by_key = {r["source"]:r for r in data["sources"]}
    banks = defaultdict(list)
    for k,r in by_key.items():
        if r["voiced_ms"]>=650:
            banks[k.split("-")[0]].append(k)
    write(f'{sum(len(v)>=2 for v in banks.values())}/{data["groups"]} groups have two duration-eligible reference recordings. '
          'No automatic enrollment, isolated verifier scores only.')
    write()
    eligible = [r for r in natural if r["eligible"]]
    g,h = split(eligible)
    pairs = {tuple(r["refs"]):r["agreement"] for r in natural}
    write(f'{sum(pairs.values())}/{len(pairs)} distinct tested reference pairs pass both frozen enrollment score checks. '
          'Agreement is reported separately to avoid selecting reference pairs by outcome.')
    write()
    table(["Class","All","Duration eligible","Insufficient","D errors / eligible"])
    for name,allrows,ok in (("Same · false rejection",pos,g),("Different · false acceptance",neg,h)):
        row(name,len(allrows),len(ok),len(allrows)-len(ok),outcomes(allrows))
    write()
    table(["Method","Same median [range]","Different median [range]","Same group-balanced median","Different group-balanced median"])
    for key,title in zip("ABCDEFG",("A ECAPA raw mean","B WeSpeaker raw mean","C centered joint mean",
            "D trained verifier","E duration centroid","F weaker reference","G quality centroid")):
        row(title,distribution(g,key),distribution(h,key),macro(g,key),macro(h,key))
    write()
    write("Only D has a trained reply threshold. Enrollment and reply failures may overlap. D is neither cosine nor a probability.")
    write()
    if eligible and all("resampled" in r for r in eligible):
        write("## Resampling sensitivity · same decision trials")
        write("Same VAD windows, both references and query re-encoded after changing the Kaiser window from β 5 to β 8.6.")
        write()
        table(["Class","N","Median absolute shift A / B / C / D","Reply decisions changed","Alternate D errors","Enrollment checks changed"])
        for title,group in (("Same",g),("Different",h)):
            if not group:
                continue
            shifts = " / ".join(fmt(median(abs(r[k]-r["resampled"][k]) for r in group)) for k in "ABCD")
            alt = [dict(r["resampled"],kind=r["kind"]) for r in group]
            row(title,len(group),shifts,sum(r["passed"]!=r["resampled"]["passed"] for r in group),
                outcomes(alt),sum(r["agreement"]!=r["resampled"]["agreement"] for r in group))
        write()
    write("## Natural duration groups")
    table(["Source ms","Same / different","Median estimated voiced ms","Insufficient","D FR","D FA"])
    for lo,hi in ((0,300),(300,500),(500,650),(650,800),(800,1000),(1000,1500),(1500,2000),(2000,3000),(3000,99999)):
        group = [r for r in natural if lo<=r["original_ms"]<hi]
        g,h = split(group)
        row(f"{lo}–<{hi}" if hi<99999 else "≥3000",f"{len(g)} / {len(h)}",
            median(r["voiced_ms"] for r in group) if group else "—",
            sum(not r["eligible"] for r in group),outcomes(g),outcomes(h))
    write()
    write("## Single-reference natural pairs by estimated voiced support")
    write("Each pair appears once by its shorter voiced duration. Medians for A / B / C. No verifier decision for a single reference.")
    write()
    table(["Shorter voiced ms","N same / different","Same A / B / C","Different A / B / C"])
    for lo,hi in ((0,300),(300,500),(500,650),(650,800),(800,1000),(1000,1500),(1500,2000),(2000,3000),(3000,99999)):
        group = [r for r in data["pairs"] if lo<=min(by_key[k]["voiced_ms"] for k in r["keys"])<hi]
        pos,neg = split(group)
        def medians(part):
            return " / ".join(fmt(median(r[k] for r in part)) for k in "ABC") if part else "—"
        row(f"{lo}–<{hi}" if hi<99999 else "≥3000",f"{len(pos)} / {len(neg)}",medians(pos),medians(neg))
    write()
    for fixed in (False,True):
        write("## Controlled durations · "+("fixed sources longer than 3 s" if fixed else "all available longer sources"))
        write("A / B / C / D are diagnostic score medians including below-floor crops. Errors exclude unsupported probes. "
              "A dash means no eligible denominator. Repeated crops are correlated.")
        write()
        table(["Crop ms","Same / different","Median voiced ms","Same A / B / C / D","Different A / B / C / D","Insufficient","D FR","D FA"])
        for ms in DURATIONS:
            group = [r for r in data["trials"] if r["crop_ms"]==ms and (not fixed or r["original_ms"]>3000)]
            g,h = split(group)
            row(ms,f"{len(g)} / {len(h)}",median(r["voiced_ms"] for r in group) if group else "—",
                scores(g),scores(h),sum(not r["eligible"] for r in group),outcomes(g),outcomes(h))
        write()
    write("## Short-reference ablation")
    write("Reference durations are synthetic per source. Scores are centered joint cosine. Query is unchanged.")
    write()
    table(["Each ms","Class","N","Median total voiced ms","One","Duration centroid","Weaker of two","Pre-encoder feature stack"])
    for ms in (300,500,650,800):
        for kind in ("same","different"):
            group = [r for r in data["learning"] if r["ms"]==ms and r["kind"]==kind]
            if group:
                row(ms,kind,len(group),median(r["speech_ms"] for r in group),
                    *(fmt(median(r[k] for r in group)) for k in ("single","centroid","independent","frame_pool")))
    write()
    write("## CPU and preprocessing")
    write(f'{data["measured_views"]} unique input views. Time per encoder call includes frontend and normalization, '
          'excluding VAD, file I/O, verifier scoring, control resampling and feature stacking.')
    for k,(p50,p95) in data["latency_ms"].items():
        write(f"- {k} p50 {p50} ms, p95 {p95} ms.")
    write(f'- Wall {data["seconds"]} s, process CPU {data["cpu_seconds"]} s, peak working set {data["peak_mib"]} MiB.')
    write(f'- Resampling mismatch {data["conversion_error"]} PCM units. Saturated output samples {data["clipped"]}/{data["samples"]}.')
    write(f'- Maximum norm error {data["max_norm_error"]:.2g}. Maximum feature mean residuals {data["max_feature_mean"]}.')
    write(f'- Alternative resampler within-recording cosine, minimum then median [ECAPA, WeSpeaker] {data["alternative_resampler_min_median"]}.')
    write()
    write("No speaker-disjoint calibration set. No threshold fitting, H, EER, minDCF or independent-pair confidence intervals. "
          "Neither clinical safety nor recognition accuracy is estimated. See docs/phase2b.md for the exact trial rules.")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended",action="store_true")
    args = parser.parse_args()
    path = FOLDER/("extended.json" if args.extended else "scores.json")
    data = json.loads(path.read_text("utf8"))
    report = summary(data)
    if args.extended and (FOLDER/"repeat.json").exists():
        repeat = json.loads((FOLDER/"repeat.json").read_text("utf8"))
        if all(repeat[k]==data[k] for k in ("sources","pairs","trials","learning")):
            report += "\n## Identical-score repeat\n\nThe same sources reproduced every score exactly. "
            report += "Timing changed, so these runs do not establish deployment latency.\n"
            for k,(p50,p95) in repeat["latency_ms"].items():
                report += f"- {k} p50 {p50} ms, p95 {p95} ms.\n"
            report += f'- Wall {repeat["seconds"]} s, CPU {repeat["cpu_seconds"]} s, peak {repeat["peak_mib"]} MiB.\n'
    path.with_suffix(".md").write_text(report,encoding="utf8")
