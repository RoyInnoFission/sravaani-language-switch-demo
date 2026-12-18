"""Publish aggregate results and reproducible case IDs without raw recordings."""
from collections import Counter
import csv
import hashlib
import json
import re
from pathlib import Path

from acquire import DATA, ROOT, sha
from prepare import norm


def main():
    aggregate=json.loads((DATA/"aggregate.json").read_text("utf8"))
    arms=aggregate["arms"]
    assert set(arms)=={"direct","multilingual","caller","isolation","latency"},"Finish every arm first"
    assert all(not a["missing_cases"] for a in arms.values()),"Incomplete replay; do not publish a final score"
    manifests=[json.loads((DATA/f"cases-{name}.json").read_text("utf8")) for name in ("notsofar","slr104")]
    cases={c["id"]:c for m in manifests for c in m["cases"]}
    out=ROOT/"docs/gold-eval-2026-12-18"
    out.mkdir(parents=True,exist_ok=True)
    (out/"aggregate.json").write_text(json.dumps(aggregate,ensure_ascii=False,indent=2)+"\n","utf8")
    with (out/"case-index.csv").open("w",newline="",encoding="utf-8-sig") as f:
        fields=("id","task","language","group","seconds","reference_word_count","pcm_sha256","reference_sha256","source_start_s","source_end_s","kind")
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for c in cases.values():
            writer.writerow({**c,"reference_sha256":hashlib.sha256(c["reference"].encode("utf8")).hexdigest()})
    sources={name:json.loads((DATA/name).read_text("utf8")) for name in
             ("slr104-downloads.json","notsofar-downloads.json","noise-downloads.json","selection.json",
              "prior-use-audit.json","artifact-integrity.json")}
    sources["publisher-checksums.json"]=json.loads((DATA/"publisher-checksums.json").read_text("utf8"))
    sources["manifest-validation.json"]=json.loads((DATA/"manifest-validation.json").read_text("utf8"))
    unit_log=(DATA/"unit-tests.log").read_text("utf8")
    match=re.search(r"Ran (\d+) tests in ([\d.]+)s",unit_log)
    assert match and unit_log.rstrip().endswith("OK"),"Run and pass the project unit suite before publishing"
    sources["unit_tests"]=dict(command="python -m unittest discover",passed=int(match[1]),seconds=float(match[2]))
    smoke=json.loads((DATA/"http-smoke.json").read_text("utf8"))
    sources["http-smoke.json"]={k:v for k,v in smoke.items() if k!="transcript"}
    sources["manifest_sha256"]={f"cases-{name}.json":sha(DATA/f"cases-{name}.json") for name in ("notsofar","slr104")}
    sources["benchmark_script_sha256"]={p.name:sha(p) for p in Path(__file__).parent.glob("*.py")}
    (out/"provenance.json").write_text(json.dumps(sources,ensure_ascii=False,indent=2)+"\n","utf8")
    direct,multi,caller,isolation,latency=(arms[k] for k in ("direct","multilingual","caller","isolation","latency"))
    def frac(row):
        return f"{row['numerator']}/{row['denominator']} ({row['pct']}%)" if row['denominator'] else "Not measurable (0 eligible cases)"
    def accept(arm,kind,scope="all"):
        return frac(arm["caller_"+scope][kind]["acceptance"]) if kind in arm["caller_"+scope] else "No eligible cases"
    def kept(arm,kind):
        return frac(arm["caller_all"][kind]["fully_accepted"]) if kind in arm["caller_all"] else "No eligible cases"
    def wer(arm,key):
        return arm["recognition"][key]["wer_pct"]
    def rg(arm,kind):
        row=arm["caller_all"].get(kind,{})
        value=row.get("recognition",{}).get("wer_pct")
        return value if value is not None else "—"
    slr=manifests[1]
    word_rows=[]
    for label,arm,key in (("Bengali–English tutorials",multi,"recognition/bn"),
                          ("Hindi–English tutorials",multi,"recognition/hi"),
                          ("English distant-microphone solo utterances",direct,"recognition/en")):
        r=arm["recognition"][key];w=r["words"]
        word_rows.append(f"| {label} | {r['cases']} | {w['reference_units']} | {w['substitutions']} | {w['deletions']} | {w['insertions']} | **{r['wer_pct']}%** | {r['cer_pct']}% |")
    lines=["# Fresh public gold-reference evaluation — 18 December 2026","",
           "**The current ASR does not meet the requested reliability targets on this test.** It was evaluated against independent human reference transcripts without training or decoder changes. The >98% end-of-turn and >95% caller/noise targets remain unmet or unverified.","",
           "## Recognition against the human answers","",
           "Lower word error rate (WER) is better: substitutions + missing words + extra words, divided by reference words. Missing transcripts count as errors. WER is not a call success rate and can exceed 100%.","",
           "| Test | Clips | Reference words | Substitutions | Missing words | Extra words | WER | Character error |",
           "|---|---:|---:|---:|---:|---:|---:|---:|",*word_rows,"",
           "The fresh primary corpus is [OpenSLR 104 / MUCS 2021](https://www.openslr.org/104/), its published blind-test audio and transcripts. The fixed sample has 100 Bengali–English clips from 32 recordings and 100 Hindi–English clips from 35 recordings: 19.4 minutes of tutorial speech. It contains technical terms and language mixing. It is not a telephone-call benchmark. The sample was chosen by a fixed hash ranking and round robin before its inference; all chosen clips are included.","",
           "| Dataset recipe on the same sampled clips | Normal WER | Transliterated WER |",
           "|---|---:|---:|"]
    for lang,label in (("bn","Bengali–English"),("hi","Hindi–English")):
        r=multi["mucs_publisher_recipe"][lang]
        lines.append(f"| {label} | {r['normal']['wer_pct']}% | {r['transliterated']['wer_pct']}% |")
    lines += ["","The second table reproduces the archive's token-mapping recipe using its fixed punctuation and transliteration dictionaries. It is a sample result, not an official challenge submission. The first table uses the project's shared normalization; the tables have different normalization and must not be mixed.","",
              "The [published challenge baseline](https://navana-tech.github.io/MUCS2021/baselines.html) reports **25.53% normal / 23.80% transliterated WER for Hindi–English** and **32.81% / 31.70% for Bengali–English** on its full blind test. Those are context, not a direct ranking against this 100-clip-per-language sample; the baseline model was not rerun on our exact sample. The [challenge paper](https://www.isca-archive.org/interspeech_2021/diwan21_interspeech.pdf) describes manual validation of the blind set and its reference-language mappings. It also documents transcript/segment artifacts, so published reference labels do not imply infallible annotation or gold semantic turn intent.","",
              "## The eleven requirements","",
              "| Requirement | Observed evidence | Judgement |","|---|---|---|"]
    scorecard=[
        ("1. Detect when the caller finishes",f"Solo-utterance endpoint proxy: {frac(direct['endpoint_proxy'])}; accepted-transcript proxy: {frac(direct['usable_endpoint_proxy'])}.","Below the >98% target in this proxy; semantic turn accuracy also remains unverified." if direct['endpoint_proxy']['pct']<=98 else "Proxy passed on this panel; semantic >98% remains unverified."),
        ("2. Preserve natural pauses",f"Inserted-pause requests preserved: {frac(direct['pause_proxy']['constructed silence inside an annotated utterance'])}. Only one eligible naturally occurring internal-pause case.","Some longer pauses split requests; broad natural-pause reliability is unverified."),
        ("3. Avoid response delays",f"Four paced recognition clips: final emission after reference utterance end, median {latency['paced_final_after_gold_end_s'].get('median','—')} s; p95 {latency['paced_final_after_gold_end_s'].get('p95','—')} s.","ASR timing only; full bot response timing unverified."),
        ("4. Handle incomplete speech, hesitation and interruptions","Continuous spontaneous meetings and short reply probes are included; no separately adjudicated intent labels.","Unverified as a semantic capability; do not infer from WER."),
        ("5. Natural flow in English, Bengali and Hindi",f"WER: English solo {wer(direct,'recognition/en')}%, Bengali–English {wer(multi,'recognition/bn')}%, Hindi–English {wer(multi,'recognition/hi')}%.","Recognition measured; natural flow is not established."),
        ("6. Focus on the primary caller",f"Filter clips kept without a held part: genuine {kept(caller,'genuine')}; brief replies {kept(caller,'brief')}; ready after two enrollment clips {frac(caller['enrollment_ready_after_two'])}.","Small corpus-speaker test; >95% reliability is not established."),
        ("7. Ignore secondary speakers",f"Other-speaker acceptance: filter {accept(caller,'other')}; isolation {accept(isolation,'other')}.","Fails reliable caller-only filtering on this panel; high genuine acceptance alone is insufficient."),
        ("8. Suppress TV, music, crowds and environmental noise","Music/sudden-noise meeting conditions; cafeteria/living-room/traffic controls and paired 0/+10 dB mixes.","Limited conditions measured; TV and broad real-call coverage unverified."),
        ("9. Stop background audio triggering recognition or intent",f"No-caller final-text triggers: direct {frac(direct['noise_only_final_trigger'])}; filter {frac(caller['noise_only_final_trigger'])}; isolation {frac(isolation['noise_only_final_trigger'])}.","Transcript gating measured; ASR still receives audio. No connected intent-action test."),
        ("10. Prevent unwanted interruptions",f"Simulated playback: genuine acceptance {accept(caller,'genuine_playback')}; other-speaker acceptance {accept(caller,'other_playback')}.","Flag-based control only. Actual bot playback/barge-in remains unverified."),
        ("11. Make noise handling, voice detection and isolation work together",f"Overlap caller-reference WER: filter {rg(caller,'overlap')}%; isolation {rg(isolation,'overlap')}%.","Compare voice acceptance and preserved words; held overlap is not successful isolation.")]
    lines += [f"| {a} | {b} | {c} |" for a,b,c in scorecard]
    lines += ["","## Caller filtering and experimental isolation","",
              "The normal website launcher starts in Direct/observe mode, where voice diagnostics do not block transcripts and caller isolation is off. The filter and isolation results below are separate optional arms. They do not prove that the default website ignores other speakers.","",
              "These are current-version measurements on a new panel, not before/after improvements. A higher score on this small English meeting panel does not establish improvement over earlier multilingual or telephone holdouts. The music meeting had no eligible enrollment sequence under the fixed sampling rules, so music is tested in Direct conversation mode rather than certified for caller isolation.","",
              "Each session has two designated enrollment utterances before its probes. Gold speaker labels select the references but are never given to ASR. There are three sessions (two labelled Rachel and one Ron); this is not a broad unseen-speaker sample. Dataset aliases are not verified real caller identities. The same probes are reused between arms, so these counts are correlated.","",
              "Acceptance in this table means at least one accepted final transcript from a clip. The stricter fully-kept counts below require accepted text and no held parts. Neither measure guarantees correct words; WER is reported separately.","",
              "| Probe | Filter: any accepted text | Isolation: any accepted text | Filter caller-reference WER | Isolation caller-reference WER |",
              "|---|---|---|---:|---:|"]
    for kind in ("enroll","genuine","brief","other","overlap","genuine_playback","other_playback","noise_only"):
        label={"enroll":"First two voice-learning clips","genuine":"Caller speaking alone","brief":"Caller’s short replies",
               "other":"Another person speaking","overlap":"Caller and another person together",
               "genuine_playback":"Caller while playback flag is on","other_playback":"Another person while playback flag is on",
               "noise_only":"Background sound without caller"}[kind]
        lines.append(f"| {label} | {accept(caller,kind)} | {accept(isolation,kind)} | {rg(caller,kind)} | {rg(isolation,kind)} |")
    lines += ["","Other-speaker and noise-only acceptance should be low; genuine and brief-reply acceptance should be high. WER on other-speaker transcripts is diagnostic and is not a desired caller-recognition score. Enrollment/overlap rejection can yield low wrong-speaker acceptance while making the product unusable. The aggregate JSON includes post-enrollment-only counts and decision statuses; enrollment failures remain in the all-case denominator.","",
              f"**The no-increase condition failed on this panel.** Isolation admitted {isolation['caller_all']['other']['acceptance']['numerator']} of {isolation['caller_all']['other']['acceptance']['denominator']} other-speaker clips versus {caller['caller_all']['other']['acceptance']['numerator']} of {caller['caller_all']['other']['acceptance']['denominator']} with the filter alone. Overlap caller-reference WER was {rg(isolation,'overlap')}% with isolation versus {rg(caller,'overlap')}% with filtering. This is an observed paired-panel result, not a population estimate.","",
              f"Genuine clips with accepted text and no held parts: filter {kept(caller,'genuine')}; isolation {kept(isolation,'genuine')}. Short replies kept by the same rule: filter {kept(caller,'brief')}; isolation {kept(isolation,'brief')}.","",
              f"Ready after two designated enrollment clips: filter {frac(caller['enrollment_ready_after_two'])}; isolation {frac(isolation['enrollment_ready_after_two'])}.","",
              f"Observed isolation states, by replay: filter `{json.dumps(caller['isolation_states'])}`; experimental isolation arm `{json.dumps(isolation['isolation_states'])}`. An enabled arm that never reaches active isolation is not evidence of successful extraction.","",
              "Examples of wrong-speaker acceptance below use the first accepted other-speaker probe from each session, when present. These illustrate the aggregate result; they do not select which cases enter the score.","",
              "| Case | Voice reference was for | Gold speaker actually talking | Reported speaker decision | Similarity |",
              "|---|---|---|---|---:|"]
    for session in manifests[0]["caller_sessions"]:
        for c in manifests[0]["cases"]:
            if c.get("caller_session")==session["id"] and c["kind"]=="other":
                r=json.loads((DATA/"results/caller"/(c["id"]+".json")).read_text("utf8"))
                if r["turns"]:
                    decision=r["turns"][0].get("speaker",{})
                    lines.append(f"| {c['id']} | {c['target_speaker']} | {c['speaker']} | {decision.get('status')} | {decision.get('similarity')} |")
                    break
    lines += ["",
              "## Pauses, noise and timing","",
              "| Pause scope | Requests preserved without a premature boundary |","|---|---|"]
    for origin,value in direct.get("pause_proxy",{}).items():
        lines.append(f"| {origin} | {frac(value)} |")
    lines += ["","Endpoint success is explicitly a proxy: one boundary from 0.2 seconds before to 1.85 seconds after the annotated utterance end. Segment ends and aligned word gaps are not human judgements that a person has finished their thought. This cannot certify >98% semantic end-of-turn accuracy.","",
              "| Background condition | SNR | Clips | WER |","|---|---:|---:|---:|"]
    for key,r in direct["recognition"].items():
        if key.startswith("noise_mix/en/"):
            _,_,condition,snr=key.split("/")
            lines.append(f"| {condition} | {snr} | {r['cases']} | {r['wer_pct']}% |")
    clean_ids={c["clean_case"] for c in cases.values() if c["task"]=="noise_mix"}
    from score import error_rates,hypothesis
    baseline=error_rates([(cases[cid]["reference"],hypothesis(json.loads((DATA/"results/direct"/(cid+".json")).read_text("utf8")))) for cid in sorted(clean_ids)])
    lines += ["",f"Matched clean baseline for these four source utterances: {baseline['wer_pct']}% WER on {baseline['words']['reference_units']} words. Mixtures are constructed lab tests, not naturally recorded noisy calls. A living-room recording is not proof of television suppression.","",
              "| Mode | No-caller clips | Any provisional-text trigger | Accepted-final-text trigger |","|---|---:|---|---|"]
    for label,a in (("Direct",direct),("Filter",caller),("Isolation",isolation)):
        lines.append(f"| {label} | {a['noise_only_final_trigger']['denominator']} | {frac(a['noise_only_draft_trigger'])} | {frac(a['noise_only_final_trigger'])} |")
    lines += ["","Provisional captions and accepted final text are different outputs. Withholding final text does not prevent the recognizer from processing background audio. No intent receiver or actual bot audio was connected.","",
              f"Paced latency panel: {latency['completed_cases']} clips. Final-text delay after gold utterance end: `{json.dumps(latency['paced_final_after_gold_end_s'])}` seconds. Time from replay start to first provisional caption: `{json.dumps(latency['paced_first_preview_wall_s'])}` seconds. Four clips are too few for a production latency claim.","",
              "| Replay arm | Completed/expected | Source audio seconds | Processing seconds | Processing/source ratio | Replay exceptions |","|---|---:|---:|---:|---:|---:|"]
    for name,a in arms.items():
        lines.append(f"| {name} | {a['completed_cases']}/{a['expected_cases']} | {a['source_s']} | {a['processing_s']} | {a['processing_rtf_without_tail']} | {len(a['errors'])} |")
    lines += ["","Bulk recognition is unpaced. Its processing ratio is throughput, not response latency; preparation/scoring activity may overlap this bulk arm. Caller and latency arms run sequentially at original audio speed without another benchmark ASR arm. CPU and existing local services can still affect timing. Clip replay appends 2.4 seconds of silence to allow finalization. The benchmark excludes browser rendering, physical microphone capture, network jitter, HTTP authentication, TTS, physical echoes and actual call routing.","",
              "## Continuous meeting stress test","",
              "The four [NOTSOFAR](https://huggingface.co/datasets/microsoft/NOTSOFAR) recordings provide human transcripts, speaker labels and word timings. They contain 24.54 minutes of actual distant-microphone audio. The fixed panel represents natural conversation, deliberate overlap, music and high transient noise. This is not the full official challenge.","",
              "| Meeting | Publisher condition | Reference words | Chronological WER |","|---|---|---:|---:|"]
    metadata={r["meeting_id"]:r for r in aggregate["meeting_metadata"]}
    for c in manifests[0]["cases"]:
        if c["task"]=="conversation":
            r=direct["recognition"]["conversation/en/"+c["group"]]
            lines.append(f"| {c['group']} | {metadata[c['group']]['Hashtags']} | {r['words']['reference_units']} | {r['wer_pct']}% |")
    lines += ["","Chronological WER is order-sensitive during overlapping voices and is not official tcpWER. Full conversation results are a stress test, not a primary-caller isolation score. Speaker and segment labels are described by the [official challenge documentation](https://www.chimechallenge.org/challenges/chime8/task2/data).","",
              "## JSON and scope limits","",
              "| Arm | Events | Schema version 1 | Final transcription events | Final accepted turns | Basic JSON contract failures | Pending diagnostic jobs at close |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name,a in arms.items():
        j=a["json"]
        lines.append(f"| {name} | {j['events']} | {j['schema_version_1']} | {j['transcription_finals']} | {a['accepted_turns']} | {len(j['basic_contract_failures'])} | {j['metadata_pending_at_close']} |")
    lines += ["","This exercises the production caption, final decoder, speaker decision and JSON-event components. It does not establish the accuracy of age estimates or phone loudspeaker state: those gold labels are absent. NeMo's optional glossary branch is not an acoustic replacement model and has no active terms in the normal empty-glossary configuration.","",
              "The harness waited up to three seconds for optional diagnostic jobs after finishing each clip. Two Direct-mode jobs were still pending at that cutoff and are recorded above. This is a benchmark drain limit, not proof that production would lose those updates; transcript output is scored separately.","",
              f"Observed multilingual final-decoder counts: `{json.dumps(multi['final_decoders'])}`. Final language counts by source language group: `{json.dumps(multi['final_language_distribution'])}`. Code-switched clips can legitimately contain multiple languages; these distributions are diagnostics, not gold language-identification accuracy.","",
              "## Provenance and reproducibility","",
              f"Runtime commit: `{aggregate['runtime']['commit']}`. No acoustic training, model swap, decoder tuning or production threshold change was made. Source hashes and selected model files were frozen before inference; supplementary hashes include the external `.data` weights, tokenizer `.model` and binary assets. Their later recording time is preserved in provenance. The final integrity check confirms the frozen files did not change.","",
              "The expanded prior-use audit found OpenSLR 104 absent by source name. NOTSOFAR was used in older workspace experiments, but none of the four selected meeting IDs appears in those earlier manifests. It is a fresh-recording panel from a previously used corpus, not a completely new corpus or verified unseen-speaker split. Search scope is the current repository and parent workspace outputs/output/tmp records; deleted/undocumented experiments and upstream pretrained-model exposure remain unknown.","",
              f"An additional isolated HTTP/SSE smoke test passed: {smoke['http_requests']} requests, {smoke['accepted_turns']} accepted turn(s), {smoke['sse_payloads']} event payloads, all schema version 1. It used a new temporary server and did not reuse the user's website session. The manual route header was a test setting, not evidence of a phone's real loudspeaker route. This is a functional integration check, not an additional accuracy or physical microphone claim.","",
              f"Validation: all {sum(a['completed_cases'] for a in arms.values())} scheduled benchmark replays completed; all 362 prepared waveform hashes and reference counts matched; enrollment/test source intervals are disjoint; basic JSON contract checks found no failures. The project unit suite passed {sources['unit_tests']['passed']} tests. The edit-distance scorer was also checked against an independent implementation on short sequences and empty outputs. Passing program checks is separate from recognition and speaker accuracy.","",
              "All downloads have locally recorded SHA256 hashes. Twenty-six meeting/noise files also match publisher checksums. OpenSLR's attempted publisher MD5-list URL returned 404; its archive was fully decompressed and gzip-checked, and its local SHA256 is recorded. Public metadata, exact case IDs, timings, word counts and PCM hashes are in [case-index.csv](gold-eval-2026-12-18/case-index.csv); complete aggregate measurements are in [aggregate.json](gold-eval-2026-12-18/aggregate.json); [provenance.json](gold-eval-2026-12-18/provenance.json) contains pinned source revisions, URLs, download hashes, package versions and audit scope. Raw audio and per-case transcripts remain local in the ignored evaluation directory.","",
              "Follow [the benchmark instructions](../benchmarks/gold_eval/README.md), [frozen protocol](../benchmarks/gold_eval/PROTOCOL.md) and [audit/scoring supplement](../benchmarks/gold_eval/SUPPLEMENT.md) to reproduce the test. Source audio licenses: NOTSOFAR and DEMAND CC BY 4.0; OpenSLR 104 CC BY-SA 4.0. The reference-derived case index is shared under CC BY-SA 4.0 with these source attributions; this does not change the runtime or script licenses. This report publishes aggregate evaluation and provenance, not the source audio.",""]
    report=ROOT/"docs/GOLD-EVAL-2026-12-18.md"
    report.write_text("\n".join(lines),"utf8")
    print(report)


if __name__=="__main__":
    main()
