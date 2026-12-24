"use strict";
(() => {
  const corrections = document.body.hasAttribute("data-corrections");
  const languageTest = document.body.classList.contains("language-test");
  const hosted = location.origin === "http://127.0.0.1:17863" ||
    (corrections && location.origin === "http://127.0.0.1:17865");
  const rate = 16000;
  const batch = 2560; // 160 ms, shortened near a pending turn endpoint.
  const maxPacket = 61440; // Drain queued audio when the CPU is catching up.
  let current = null;
  let eventSource = null;
  let downloadTurn = null;
  let displayedSession = null;

  function showAsrEvents(s, path) {
    if (corrections || !path) return;
    eventSource?.close();
    downloadTurn = null;
    s.displayedMetadataTurn = 0;
    el("micDownloadTurn").disabled = true;
    el("micTranscriptionEvent").textContent = el("micMetadataEvent").textContent = "—";
    el("micLoudspeaker").textContent = "Unknown";
    el("micLoudspeakerEvent").textContent = "—";
    if (s.ageTurn === undefined) {
      s.ageTurn = 0;
      el("micAge").textContent = "Waiting for speech";
      el("micAgeHelp").textContent = "Broad voice estimate. Speak a clear reply, then pause.";
    }
    el("micEndpoint").textContent = "Waiting for a reply";
    el("micPace").textContent = "Waiting for speech";
    el("micPauseHelp").textContent = "Estimated words per minute while speaking, excluding pauses.";
    el("micEndpointDetail").textContent = "A boundary appears when the model finishes a turn.";
    const stream = eventSource = new EventSource(path);
    s.events = stream;
    el("micEventStatus").textContent = "Connecting to the event feed…";
    stream.onopen = () => {
      if (eventSource === stream) el("micEventStatus").textContent = "Showing the latest event data.";
    };
    for (const [event, output] of [["transcription", "micTranscriptionEvent"], ["asr_metadata", "micMetadataEvent"]]) {
      stream.addEventListener(event, message => {
        if (eventSource !== stream) return;
        const payload = JSON.parse(message.data);
        if (event === "asr_metadata") {
          if (payload.scope === "caller_route") {
            el("micLoudspeaker").textContent = payload.caller_loudspeaker;
            el("micLoudspeakerEvent").textContent = JSON.stringify(payload, null, 2);
            return;
          }
          const age = payload.detected_age;
          const validAge = age && Number.isFinite(age.min_years) && Number.isFinite(age.max_years) &&
            age.min_years >= 0 && age.max_years <= 120 && age.min_years <= age.max_years &&
            payload.accepted !== false && payload.speaker?.accepted !== false;
          if (validAge && payload.turn_id >= s.ageTurn) {
            s.ageTurn = payload.turn_id;
            el("micAge").textContent = age.min_years + "–" + age.max_years + " years";
            el("micAgeHelp").textContent = "Apparent age from voice · turn " + payload.turn_id + ". Uncalibrated estimate; it can differ from your actual age.";
          } else if (!s.ageTurn) {
            const status = payload.senior_voice?.status;
            el("micAge").textContent = status === "pending" ? "Estimating…" :
              status === "unavailable" ? "Unavailable" : "More clear speech needed";
            el("micAgeHelp").textContent = payload.accepted === false || payload.speaker?.accepted === false
              ? "This reply was held by the voice filter." : "Speak a longer clear reply, then pause.";
          } else if (payload.turn_id >= s.ageTurn) {
            el("micAgeHelp").textContent = "Last available estimate · turn " + s.ageTurn +
              ". This reply has no new age reading. The range is approximate.";
          }
          // Age jobs finish independently. A valid delayed age can update
          // its own display while the latest turn's JSON stays in place.
          if (payload.turn_id < s.displayedMetadataTurn) return;
          s.displayedMetadataTurn = payload.turn_id;
          const end = payload.end_of_turn;
          if (Number.isFinite(end?.endpoint_s)) {
            el("micEndpoint").textContent = "Turn " + payload.turn_id + " ended";
            el("micEndpointDetail").textContent = "Boundary " + end.endpoint_s.toFixed(2) +
              " s · " + (payload.accepted === false || payload.speaker?.accepted === false ? "Held" : "Kept") +
              (end.reason ? " · " + end.reason.replaceAll("_", " ") : "");
          }
        }
        el(output).textContent = JSON.stringify(payload, null, 2);
        if (event === "transcription" && payload.final) s.finalTranscriptEvent = payload;
        const transcript = s.finalTranscriptEvent;
        if (event === "asr_metadata" && transcript?.stream_id === payload.stream_id &&
            transcript.turn_id === payload.turn_id) {
          downloadTurn = {transcription: transcript, asr_metadata: payload};
          el("micDownloadTurn").disabled = false;
        }
      });
    }
    stream.onerror = () => {
      if (eventSource === stream) el("micEventStatus").textContent = s.finished
        ? "The event feed has ended." : "The event feed was interrupted. The transcript can still update.";
    };
  }

  function message(text, error = false) {
    el("micStatus").textContent = text;
    el("micStatus").dataset.error = String(error);
  }
  function stage(text, phase) {
    const badge = el("micStage");
    badge.textContent = text;
    if (!corrections) badge.dataset.phase = phase;
  }
  function button(label, busy = false, disabled = false) {
    el("micButtonText").textContent = label;
    el("micToggle").classList.toggle("recording", busy);
    el("micToggle").disabled = disabled;
    if (!corrections) updateModeControls();
  }
  const targetOnly = el("dialogueForm")?.dataset.targetOnly === "on";
  const adaptive = el("dialogueForm")?.dataset.adaptive === "on";
  const focus = el("dialogueForm")?.dataset.focus === "on";
  const classic = el("dialogueForm")?.dataset.classic === "on";
  function updateModeControls() {
    const detector = el("micLanguageDetection");
    if (targetOnly || adaptive) detector.checked = true;
    detector.disabled = targetOnly || adaptive || current !== null;
    el("micSpeechCheck").disabled = current !== null || !detector.checked;
    const speechMode = el("micSpeechCheck").value;
    const modeHelp = {
      guard: "Speak naturally, one person at a time. The first reply helps identify your voice. Pause briefly before the next reply.",
      isolate: "Say two clear replies, with a pause between them. The trial separates your voice from the background after it learns your voice.",
      observe: "Speak directly to the microphone. Speech detection finds your replies, and voice checks appear as diagnostics. Enrollment does not block your words. Other audible speech can also be transcribed.",
      off: "Keep every transcript with the voice filter turned off.",
      original: "Use the voice filter before sending finished replies to the local assistant.",
    };
    if (el("dialogueForm")?.dataset.firstReply === "on") {
      modeHelp.guard = "The first reply is kept while the filter learns the voice. Let the caller speak first.";
      modeHelp.original = "The first reply goes to the local assistant while the filter learns your voice. Let the caller speak first. Replies play automatically when a local voice is available.";
    }
    if (adaptive) {
      modeHelp.guard = focus
        ? ""
        : "Speak naturally from the first word. Voice learning runs in the background. Early replies may include nearby voices.";
      modeHelp.original = modeHelp.guard + " Only voice-matched replies go to the local assistant.";
    }
    if (targetOnly) {
      const setup = "Speak alone for the first 7 seconds to set up your voice. Wait for Ready before your first reply. Setup audio is never transcribed.";
      modeHelp.guard = setup;
      modeHelp.original = setup + " Only verified replies go to the local assistant. Use headphones.";
    }
    el("micModeHelp").textContent = detector.checked
      ? modeHelp[speechMode] : "The player writes the words with language tracking and the voice filter turned off.";
    if (!displayedSession) {
      const guarded = ["guard", "isolate", "original"].includes(speechMode);
      updateVoiceStatus({speechMode: detector.checked ? (guarded ? "guard" : speechMode) : "off",
        isolatedTrial: detector.checked && speechMode === "isolate"});
    }
  }
  function mode(live) {
    if (live) {
      audio.pause();
      if (hosted && !current) {
        request({id:crypto.randomUUID(), seq:0}, "prepare", undefined, false).catch(()=>{});
      }
    }
    else if (current) stop(current);
    el("micView").hidden = !live;
    el("replayView").hidden = live;
    el("replayMode").setAttribute("aria-pressed", String(!live));
    el("micMode").setAttribute("aria-pressed", String(live));
    el("modeStatus").textContent = live ? "On this device" : "Saved recordings";
    if (!live) drawWave();
  }

  async function request(s, action, body, retry = true) {
    let response;
    const options = {method:"POST",headers:{"X-Stream-Id":s.id, "X-Sequence":String(s.seq),
      "Content-Type":"application/octet-stream", "X-Speech-Check":s.speechMode || "off",
      "X-Language-Detection":s.detectLanguage === false ? "off" : "on"},
      body,signal:AbortSignal.timeout(action === "start" || action === "prepare" ? 120000 : 60000)};
    if (action === "draft" || action === "draft-end") {
      options.headers["X-Sequence"] = String(s.draftSeq);
      options.headers["X-Draft-Offset"] = String(s.draftOffset);
      options.signal = AbortSignal.timeout(10000);
    }
    if (action === "start" && s.retention) options.headers["X-Retention"] = "on";
    if (action === "start" && !corrections) options.headers["X-Live-Preview"] = "on";
    if (!corrections) options.headers["X-Endpoint-Context"] = el("micReplyType").value;
    if (action === "start" && s.isolatedTrial) options.headers["X-Caller-Isolation"] = "on";
    if ((action === "audio" || action === "finish") && s.packetDuringPlayback) {
      options.headers["X-During-Playback"] = "on";
    }
    try {
      response = await fetch("/api/" + action, options);
      if (!response.ok) {
        const result = await response.json();
        throw Object.assign(Error(result.error || "Local server error."), {server:true});
      }
      return await response.json();
    } catch (error) {
      if (!error.server && retry && s === current) return request(s, action, body, false);
      throw error;
    }
  }
  function release(s) {
    fetch("/api/release",{method:"POST",headers:{"X-Stream-Id":s.id},keepalive:true}).catch(()=>{});
  }
  function freeDevice(s) {
    clearTimeout(s.drainTimer);
    s.media?.getTracks().forEach(track => track.stop());
    if (s.node) { s.node.port.onmessage = null; s.node.disconnect(); }
    s.source?.disconnect();
    if (s.ctx && s.ctx.state !== "closed") s.ctx.close().catch(()=>{});
    el("micLevel").value = 0;
  }
  function abandon(s, reason, error) {
    if (current !== s) return;
    current = null;
    clearTimeout(s.checkTimer);
    s.events?.close();
    freeDevice(s);
    s.queue.length = 0;
    release(s);
    button("Start microphone");
    message(reason,error);
    stage("Stopped", "ready");
    if (focus) paintProgress(s, true);
    if (!corrections) {
      el("micDraft").hidden = true;
      el("micCaption").replaceChildren();
      el("micProgress").hidden = true;
      el("micEmpty").hidden = !!(s.turns.length || s.heldCount);
      if (!s.committed.length) el("micEmpty").textContent = "Start the microphone to try again.";
    }
  }

  function paint(s, final = false) {
    if (corrections) {
      const list = el("changes");
      list.replaceChildren();
      for (const [rows, label] of [[s.committed,"Confirmed"], [s.partial,"Provisional"]]) {
        for (const row of rows) for (const [before, after] of row.edits) {
          const item = document.createElement("li");
          item.textContent = before + " → " + after;
          const detail = document.createElement("small");
          detail.textContent = label;
          item.append(detail);
          list.append(item);
        }
      }
      el("empty").hidden = !!list.children.length;
      el("empty").textContent = s.turns.length ? "No word corrections detected." : "Waiting for a word correction…";
      el("micStage").textContent = s.turns.length + " completed turns";
      return;
    }
    const live = s.route;
    const draft = final ? "" : s.preview === undefined
      ? s.partial.map(row => row.text).filter(Boolean).join(" ") : s.preview?.text || "";
    const lang = s.languagePending ? null : s.preview && "display_language" in s.preview
      ? s.preview.display_language : s.preview?.language ||
        (s.preview === undefined && live?.language) || captionLanguage(s.turns.at(-1));
    el("micLang").dataset.lang = lang || "";
    el("micLang").textContent = !s.detectLanguage ? "Tracking off" :
      s.languagePending ? "Detecting…" : names[lang] || "—";
    const caption = el("micCaption");
    caption.lang = s.preview?.language || s.partial.at(-1)?.language || "";
    // Highlight agreement without treating it as a final transcript. Keep
    // the two text runs in place so refreshing the tail preserves selection.
    const count = s.preview?.agreed_words || 0;
    if ((!focus || classic) && (caption.textContent !== draft || caption.dataset.agreed !== String(count))) {
      const words = draft.split(/\s+/u);
      const prefix = count ? words.slice(0, count).join(" ") + " " : "";
      const suffix = words.slice(count).join(" ");
      if (!caption.firstElementChild) {
        caption.replaceChildren(document.createElement("span"), document.createElement("span"));
      }
      if (caption.firstChild.textContent !== prefix) caption.firstChild.textContent = prefix;
      if (caption.lastChild.textContent !== suffix) caption.lastChild.textContent = suffix;
      caption.dataset.agreed = String(count);
    }
    el("micDraft").hidden = !draft || final;
    el("micDraftStatus").hidden = s.speechMode !== "guard";
    el("micEmpty").hidden = !!(s.turns.length || s.heldCount || draft || (s.listening && !final));
    el("micEmpty").textContent = final ? "No finished replies in this recording." : "Start the microphone to see your words here.";
    if (focus && (!final || !classic)) paintDraft(s);
    paintProgress(s, final);
    el("micKeptCount").textContent = s.turns.length+(s.localReplies?.size || 0);
    el("micHeldCount").textContent = s.heldCount;
    updateVoiceStatus(s);
    if (el("micTimeline").open) paintTimeline(s);
    if (final) stage("Finished", "ready");
    if (el("micAsrEvents").open) paintLanguageScore(s);
  }

  function updateVoiceStatus(s) {
    const checkOn = ["guard", "observe"].includes(s.speechMode);
    el("micVoiceStatus").textContent = s.speechMode === "observe" ? "Direct microphone · diagnostic check" : !checkOn ? "Voice check off" :
      s.voiceHint || (s.callerReady ? "Voice learned" : adaptive ? "Learning during conversation" : "Waiting to learn your voice");
    const matchRow = el("micMatchRow");
    if (matchRow) {
      matchRow.hidden = !adaptive || s.speechMode !== "guard";
      const match = s.voiceComparison;
      el("micMatchScores").textContent = match
        ? modelScores(match) + " · " + (match.kept ? "Passed filter" : "Filtered") +
          " at " + (match.end_ms / 1000).toFixed(1) + " s"
        : "Waiting for another sample";
      const t = s.speakerTiming;
      if (t) {
        if (focus && t.learning) el("micVoiceStatus").textContent = "Learning your voice";
        if (focus && t.focus_error) el("micVoiceStatus").textContent = "Voice unconfirmed";
        if (focus && t.references === 2) el("micVoiceStatus").textContent = "Caller focus active";
        if (t.selection_required) {
          el("micVoiceStatus").textContent = classic ? "Multiple voices · continuing with provisional replies"
            : "Multiple possible callers. Restart with the intended caller alone to confirm.";
        }
        const p = t.probe;
        if (!match && p) el("micMatchScores").textContent = "No comparison at " + (p.end/16000).toFixed(1) + " s";
        const detail = p ? " · " + (p.retry ? "Retry · " : "") + p.reason + " (" + Math.round((p.end-p.start)/16) +
          " ms, decision " + p.elapsed_ms + " ms" +
          (p.overlap == null ? "" : ", overlap " + Math.round(100*p.overlap) + "%") + ")" : "";
        el("micMatchScores").textContent += detail + " · Anchors " + t.references + " (" + t.anchor_ms +
          " ms) · Provisional " + t.provisional + " · Buffered " + t.buffered_ms +
          " ms · Uncertain " + t.uncertain_ms + " ms · Recovered " + t.recovered_ms + " ms" +
          " · Passed " + t.passed_ms + " ms · Voice mismatch " + t.other_ms + " ms" +
          " · Alternate profiles " + t.alternate_profiles;
        if (focus && t.last_opening_failure) el("micMatchScores").textContent +=
          " · Opening attempts held " + t.opening_failures + " · Last buffered " +
          t.last_opening_failure.buffered_ms + " ms";
      }
    }
    const isolationLabels = {active: "On", learning_voice: "Waiting for a clear voice sample",
      unavailable: "Unavailable"};
    el("micIsolation").textContent = focus && s.speakerTiming?.focus_error ? "Opening withheld" : adaptive
      ? ({ready:"Ready for overlap", unavailable:"Unavailable", learning_voice:"Learning during conversation"}[s.isolation] || "Learning during conversation")
      : targetOnly ? (s.callerReady ? "On" : "Voice setup required") : s.isolatedTrial
      ? isolationLabels[s.isolation] || "Waiting for a clear voice sample" : "Off";
  }

  function paintLanguageScore(s) {
    if (s.languagePending) {
      el("micRoute").textContent = "Listening for a clear language signal…";
      return;
    }
    const live = s.route;
    const latest = live?.counts ? live : s.turns.at(-1);
    el("micRoute").textContent = !s.detectLanguage ? "Language tracking is off." : latest?.counts
      ? describe(latest) : "Scores appear after you start speaking.";
  }

  function paintTimeline(s) {
    const rows = s.committed.concat(s.partial);
    const history = el("micRows");
    const follow = history.scrollHeight - history.scrollTop - history.clientHeight < 20;
    history.replaceChildren();
    for (const row of rows) {
      const div = node("div",undefined,"mic-row " + (row.language || ""));
      const timestamp = row.start.toFixed(2) + "–" + row.end.toFixed(2) + " s";
      div.append(node("span",row.language ? names[row.language] + " · " + timestamp : timestamp,"stamp"));
      const words = node("p",row.text || "…","words");
      if (row.language) words.lang = row.language;
      div.append(words);
      if (row.roman_bangla) div.append(node("p", "Bengali in Latin letters · " + row.roman_bangla, "raw-ctc"));
      if (row.raw_ctc?.text) div.append(node("p", "First model reading (raw CTC) · " + row.raw_ctc.text, "raw-ctc"));
      history.append(div);
    }
    if (!rows.length) history.append(node("p", "No transcript spans yet.", "empty"));
    if (follow) history.scrollTop = history.scrollHeight;
    const switches = el("micSwitches");
    switches.replaceChildren();
    let prior;
    for (const row of rows) {
      if (row.switch_supported === false) continue;
      if (names[row.language] && names[prior] && row.language !== prior) {
        const change = node("p",undefined,"mic-change");
        change.append(node("span",row.start.toFixed(2) + " s","stamp"),
          node("span",names[prior] + " → " + names[row.language]));
        switches.append(change);
      }
      prior = row.language;
    }
    if (!switches.children.length) switches.append(node("p",
      s.detectLanguage ? "No switch detected." : "Language switch detection is off.","empty"));
  }

  function describe(turn) {
    if (turn.language_detection_enabled === false) return "Language tracking is off.";
    if (!turn.counts || !turn.percent) return "No language scores for this turn.";
    const parts = ["bn", "hi", "en"].map(lang => names[lang] + " " + turn.percent[lang] + "% (" + turn.counts[lang] + ")");
    if (turn.counts.unknown) parts.push("Unassigned " + turn.percent.unknown + "% (" + turn.counts.unknown + ")");
    const reasons = {
      neutral: "Acknowledgements, fillers and numbers do not change the language.",
      insufficient_words: "Waiting for more distinct words.",
      mixed: "The languages are too close to confirm a change.",
      audio_conflict: "The audio did not confirm the script.",
      phonetic_conflict: "The words may be written phonetically in another script.",
      supported: "Enough evidence to choose the language."
    };
    if (turn.switch_candidate) parts.push(names[turn.switch_candidate] + " · " + turn.switch_words +
      " distinct words (minimum " + turn.switch_min_words + ")");
    if (reasons[turn.switch_reason]) parts.push(reasons[turn.switch_reason]);
    if (turn.words) parts.push(turn.conditioned_spans ? "Used a language-specific decoder for matching words." : "Used the multilingual decoder.");
    return parts.join(" · ");
  }

  const checkLabels = {
    reference_pending: "Learning your voice",
    reference_required: "Waiting for a second voice sample",
    unverified_speaker: "Voice match uncertain",
    reference_ready: "Voice learned",
    caller_match: "Voice matched",
    other_voice_possible: "Possibly another voice",
    uncertain: "Voice match uncertain",
    overlap: "Voices may overlap",
    short: "Too short to check the voice",
    busy: "Voice check was busy",
    model_missing: "Voice check unavailable",
    model_error: "Voice check could not finish"
  };

  function fact(list, label, value, help) {
    const item = node("div", undefined, "turn-fact");
    const description = node("dd", value);
    if (help) description.append(node("small", help, "turn-fact-help"));
    item.append(node("dt", label), description);
    list.append(item);
  }

  function modelScores(score) {
    return "ECAPA " + score.ecapa.toFixed(3) + " · WeSpeaker " + score.wespeaker.toFixed(3) +
      " · Combined " + score.combined.toFixed(3);
  }

  function speakerFacts(list, speaker) {
    if (!speaker) return;
    fact(list, "Voice check", speakerResult(speaker), "The player’s estimate of who spoke.");
    speaker.model_scores?.forEach((score, i) => {
      fact(list, "Voice match · fragment " + (i + 1), modelScores(score),
        "Cosine similarity to the opening sample. Higher means closer. These scores are not probabilities.");
    });
    speaker.confirmation_scores?.forEach((score, i) => {
      if (score) fact(list, "Confirmation · fragment " + (i + 1), modelScores(score),
        "Similarity to the second independent reference before this turn.");
    });
    if (speaker.opening_examples != null) fact(list, "Additional opening samples", String(speaker.opening_examples));
    if (speaker.fragment_scores) fact(list, "Voice scores by fragment", speaker.fragment_scores.join(" / "),
      "Each value compares a fragment against the initial voice sample. These scores are not probabilities.");
    if (speaker.reference_count != null) fact(list, "Voice samples retained", String(speaker.reference_count));
    if (speaker.probe_ms) fact(list, "Checked speech", speaker.probe_ms.join(" + ") + " ms");
    if (speaker.joint_similarity != null) fact(list, "Combined voice score", String(speaker.joint_similarity));
    if (speaker.caller_isolation === "active") {
      fact(list, "Caller-only audio", "On", "The decoder received the extracted caller audio.");
    }
    if (speaker.similarity != null) fact(list, "Voice similarity", String(speaker.similarity), "Higher scores indicate a closer match to the learned voice.");
    if (speaker.overlap_pct != null) fact(list, "Overlapping voices", speaker.overlap_pct + "%", "How much of the checked audio seemed to contain simultaneous voices.");
    if (speaker.confident_overlap_pct != null) fact(list, "High-confidence overlap", speaker.confident_overlap_pct + "%");
    if (speaker.voice_activity_pct != null) fact(list, "Speech detected", speaker.voice_activity_pct + "% of checked audio");
    const activity = speaker.caller_activity;
    if (activity) fact(list, "Speaker activity", "Caller " + activity.caller_ms + " ms · Other voice " +
      activity.other_ms + " ms · Overlap " + activity.overlap_ms + " ms", "Estimated speech times from the voice check.");
  }

  async function readChecks(s) {
    s.checkTimer = null;
    if (!s.checkRows.size) return;
    try {
      const result = await request(s, "speech-check", undefined, false);
      for (const check of result.checks) {
        const row = s.checkRows.get(check.turn);
        if (!row) continue;
        row.caption.textContent = checkLabels[check.status] || "Voice check complete";
        if (check.status === "reference_ready") s.callerReady = true;
        if (displayedSession === s) updateVoiceStatus(s);
        if (check.score != null) fact(row.facts, "Voice similarity", check.score.toFixed(2), "Higher scores indicate a closer match to the learned voice.");
        if (check.overlap != null) fact(row.facts, "Overlapping voices", Math.round(check.overlap * 100) + "%");
        if (check.elapsed_ms != null) fact(row.facts, "Voice check time", check.elapsed_ms + " ms");
        s.checkRows.delete(check.turn);
      }
    } catch {
      // Diagnostics should never interfere with live ASR.
    }
    for (const [turn, row] of s.checkRows) {
      if (performance.now() - row.started > 15000) {
        row.caption.textContent = "Voice check timed out";
        s.checkRows.delete(turn);
      }
    }
    if (s.checkRows.size && !s.checkTimer) s.checkTimer = setTimeout(() => readChecks(s), 350);
    if (!s.checkRows.size && s.finished) release(s);
  }

  function captionLanguage(turn) {
    if (!turn || turn.language_detection_enabled === false) return null;
    return turn.language;
  }

  function addTurn(s, turn, captureSeconds, held = false) {
    if (corrections) return;
    if (!held && (s.conversation || languageTest) && (!adaptive || turn.receipt)) {
      window.dispatchEvent(new CustomEvent("mic-turn-final", {detail:turn}));
    }
    if (turn.speaker?.reference_ready) s.callerReady = true;
    if (turn.speaker) s.voiceHint = s.callerReady ? "" : speakerResult(turn.speaker);
    if (!s.callerReady && ["first_reply", "learning_caller"].includes(turn.speaker?.status)) s.voiceHint = "Learning your voice";
    const row = node("article", undefined, "live-turn");
    row.dataset.kept = String(!held);
    row.dataset.sample = String(Math.round(turn.endpoint_s*rate));
    const top = node("div", undefined, "live-turn-top");
    const header = node("h3", "Turn " + turn.id);
    const language = captionLanguage(turn);
    if (names[language]) {
      header.append(node("span", names[language], "turn-language"));
    }
    top.append(header, node("span", held ? "Held" : adaptive && !turn.receipt ? "Provisional" : "Kept", "turn-state"));
    row.append(top);
    if (!held) {
      const words = node("p", turn.transcript, "words");
      if (language) words.lang = language;
      row.append(words);
      if (classic && !turn.receipt) {
        const ranges = s.committed.filter(r=>r.end <= turn.endpoint_s+.01 &&
          r.start >= (s.lastTurnEnd || 0)-.01);
        if (ranges.length) {
          const preview = s.previousReading?.id === turn.id ? s.previousReading.text : "";
          const marker = node("p","Earlier wording retained · speaker unconfirmed","turn-reason");
          marker.hidden = true;
          row.append(marker);
          const entry = {turn, words, ranges, original:turn.transcript, preview, marker};
          (s.localReadings ||= []).push(entry);
        }
      }
    }
    if (classic) s.lastTurnEnd = turn.endpoint_s;
    let observationCaption;
    if (turn.speaker || s.observe) {
      observationCaption = node("p", turn.speaker ? speakerResult(turn.speaker) : "Checking the voice…", "turn-reason");
      row.append(observationCaption);
    }
    const details = node("details", undefined, "turn-details");
    details.append(node("summary", "Turn details"));
    const facts = node("dl", undefined, "turn-facts");
    details.append(facts);
    if (!held) {
      if (classic && !turn.receipt) fact(facts, "Final decoder reading", turn.transcript,
        "If the final reading loses much of the phrase, an earlier reading can remain visible above.");
      fact(facts, "Language breakdown", describe(turn), "A word can be counted under a different language from the one shown for the whole turn.");
      if (turn.interruption != null) fact(facts, "Interruption", String(turn.interruption),
        "1 means verified caller speech interrupted a playing reply.");
      if (turn.voice_activity_ms != null) {
        fact(facts, "Voice activity", (turn.voice_activity_ms / 1000).toFixed(2) + " s",
          (turn.silence_ms / 1000).toFixed(2) + " s without detected speech in this turn.");
        if (turn.average_speech_wpm) fact(facts, "Conversation average", turn.average_speech_wpm + " words/min",
          "Total recognized words divided by total speaking time.");
      }
      if (turn.speech_wpm) fact(facts, "Speaking pace", "About " + turn.speech_wpm + " words/min", "Based on recognized words and time spent speaking.");
      if (turn.pause_policy) fact(facts, "Pause before closing", (turn.pause_policy.wait_ms / 1000).toFixed(2) + " s", "How long the model waited after speech stopped.");
      if (turn.roman_bangla) fact(facts, "Bengali in Latin letters", turn.roman_bangla, "How the Bengali sounds, written using English letters.");
      if (turn.raw_ctc?.text) fact(facts, "First model reading (raw CTC)", turn.raw_ctc.text, "The speech model’s initial reading before the player selected the final text.");
    }
    if (turn.last_speech_s != null && Number.isFinite(captureSeconds)) {
      const delay = Math.max(0, captureSeconds - turn.last_speech_s);
      fact(facts, "Time to " + (held ? "decision" : "text"), delay.toFixed(2) + " s", "From the detected end of speech until the player showed this result.");
    }
    const reasons = {short:"too brief", other:"voice mismatch", uncertain:"uncertain voice",
      timeout:"check timed out", playback:"playback", busy:"checker busy", overlap:"overlapping voices", competing_voice:"competing voice", shutdown:"worker stopped", flush_budget:"deadline reached"};
    for (const span of turn.speaker?.filtered_spans || []) {
      fact(facts, "Filtered audio", (span.start_ms/1000).toFixed(2) + "–" + (span.end_ms/1000).toFixed(2) +
        " s · " + (reasons[span.reason] || "check unavailable"),
        "This interval was excluded from the final decoder input. Times are from the start of the session.");
    }
    speakerFacts(facts, turn.speaker);
    if (turn.speaker && adaptive) {
      const verified = turn.speaker.accepted && turn.speaker.reference_ready && turn.speaker.voice_match;
      fact(facts, "Speaker permission", verified ? "Verified" : "Withheld");
      if (Number.isFinite(turn.processed_through_s) && Number.isFinite(turn.last_speech_s)) {
        fact(facts, "Audio received after speech", Math.round(1000 * Math.max(0,
          turn.processed_through_s - turn.last_speech_s)) + " ms",
          "Capture time from detected speech end to the packet containing the decision.");
      }
    }
    if (facts.children.length) row.append(details);
    if (s.observe && !held) {
      s.checkRows.set(turn.id, {caption: observationCaption, facts, started: performance.now()});
      if (!s.checkTimer) s.checkTimer = setTimeout(() => readChecks(s), 150);
    }
    const list = el("micTurns");
    const before = Array.from(list.children).find(item=>Number(item.dataset.sample)<Number(row.dataset.sample));
    list.insertBefore(row,before || null);
  }

  function speakerResult(speaker) {
    const labels = {
      unresolved_tail: "Last words uncertain · local only",
      target_selection_required: classic ? "Multiple voices detected. Speaker unconfirmed."
        : "Multiple possible callers. Restart with the intended caller alone.",
      reference_pending_match: "Voice profile ready. Waiting for an independent reply.",
      verification_pending: "The voice check was not ready when this reply ended.",
      verification_unavailable: "The voice check could not finish. Try Direct microphone mode.",
      insufficient_voice_evidence: "Not enough voice evidence to verify this reply. Try Direct microphone mode.",
      reference_pending: "First sample received. Please repeat your answer after a short pause.",
      learning_caller: "Reply kept while learning your voice. Speaker not yet verified.",
      separated_caption: "Separated from overlapping voices. Provisional caption only.",
      pooled_match: "Your two reference samples jointly support this caption. Speaker verification is pending.",
      profile_match: "Matched your earlier replies. Caption only while verification is uncertain.",
      opening_match: "Opening voice matched. Caption only while the second voice check is uncertain.",
      first_reply: "First reply kept while learning your voice. Speaker not yet verified.",
      reference_brief: "Two brief samples received. Please confirm once more.",
      reference_mismatch: "The samples sounded different. Please repeat your answer on your own.",
      reference_uncertain: "The voice match was uncertain. Please try again at your normal volume.",
      reference_ambiguous: "The samples were inconsistent. I could not confirm the speaker.",
      reference_required: "Say another reply on your own to confirm your voice.",
      unverified_speaker: "I couldn't confirm the voice. Please repeat your reply.",
      reference_ready: "Voice learned", caller_match: "Voice matched",
      overlap: "Voices overlapped. Please speak one at a time and try again.",
      background_noise: "Please move somewhere quieter and repeat that.",
      other_speaker: "The voice sounded different from yours.",
      non_speech: "This sounded like background noise.",
      no_transcript: "The model could not make out the words.",
      busy: "Voice check was busy", pending: "Voice check still in progress", unavailable: "Voice check unavailable",
      short: "Kept because the reply was brief", speaker_uncertain: "Kept with an uncertain voice match",
    };
    return labels[speaker.status] || "Voice decision recorded";
  }

  // Separate audio clock and request chain. Never await a speaker decision here.
  function tracePacket(s, branch, fields) {
    const history = s.progress ||= [];
    if (history.length >= 256) {
      history.shift();
      s.expiredEvents = (s.expiredEvents || 0)+1;
    }
    history.push({branch, ...fields});
  }

  function queueDraft(s, part) {
    if (!focus || s.draftFailed || s !== current) return;
    if (part) {
      s.draftQueue.push(part);
      s.draftSamples += part.length;
    }
    if (s.draftSamples > 12*rate) {
      // Only the auxiliary queue is capped. The normal decoder still
      // receives the entire capture. Keep the draft clock aligned.
      while (s.draftSamples > 10*rate) {
        const gap = s.draftQueue.shift().length;
        s.draftSamples -= gap;
        s.draftMissed = (s.draftMissed || 0)+gap;
      }
      message("Live draft catching up. Some draft words may be missing.", true);
    }
    if (!s.draftWork && (s.flushed || s.draftSamples >= 7680)) {
      s.draftWork = sendDraft(s).finally(()=>{ s.draftWork = null; });
    }
  }

  async function sendDraft(s) {
    const limit = 7680;
    try {
      while (s === current && !s.draftFailed && (s.draftSamples >= limit || s.flushed)) {
        // Catch up by decoding a larger contiguous block once. Preserve
        // all samples instead of paying for intermediate partial redraws.
        const pcm = new Int16Array(Math.min(4*limit,s.draftSamples));
        for (let at = 0; at < pcm.length;) {
          const block = s.draftQueue[0];
          const n = Math.min(block.length,pcm.length-at);
          pcm.set(block.subarray(0,n),at);
          if (n === block.length) s.draftQueue.shift();
          else s.draftQueue[0] = block.subarray(n);
          at += n;
          s.draftSamples -= n;
        }
        const last = s.flushed && !s.draftSamples;
        s.draftOffset = s.samples-s.draftSamples-pcm.length;
        let result;
        try {
          result = await request(s,last ? "draft-end" : "draft",pcm.buffer);
        } catch {
          if (s !== current) return;
          s.draftSeq++;
          s.draftMissed = (s.draftMissed || 0)+pcm.length;
          message("A draft update was missed. Transcription continues.",true);
          if (last) { s.draftFailed = true; return; }
          continue;
        }
        if (s !== current) return;
        s.draftSeq++;
        if (result.through < s.draftThrough || result.revision <= s.lastRevision) {
          s.stale = (s.stale || 0)+1;
          if (last) return;
          continue;
        }
        s.lastRevision = result.revision;
        s.draftThrough = result.through;
        if (result.rows.length) s.lastWordSample = result.rows.at(-1).start;

        if (result.rows.length && s.firstDraftMs == null) {
          s.firstDraftMs = Math.round(performance.now()-s.captureStartMs);
        }
        tracePacket(s,"draft",{seq:s.draftSeq-1,
          start:s.draftOffset, end:result.through, replace:result.replace_from,
          queued:s.draftSamples, words:result.rows.length});
        reviseDraft(s, result);
        paintDraft(s);
        if (last) return;
      }
    } catch {
      s.draftFailed = true;
      s.draftQueue.length = 0;
      if (s === current) message("Live draft unavailable. Caller filtering continues.", true);
    }
  }

  function shortened(earlier, later) {
    const units = text=>text.match(/[\p{L}\p{N}]+[\p{L}\p{M}\p{N}]*/gu) || [];
    const a = units(earlier), b = units(later);
    if (a.length < 3 || b.length >= a.length) return false;
    return b.length*2 <= a.length && b.join("").length*2 <= a.join("").length;
  }

  function reviseDraft(s, result) {
    const before = s.draftWords.filter(w=>w.start < result.replace_from);
    let next = result.rows;
    if (classic) {
      const prior = s.draftWords.slice(before.length);
      if (prior.length > next.length) s.revisedAway = (s.revisedAway || 0)+prior.length-next.length;
      const cutoff = (prior.at(-1)?.start || 0)+rate*.16;
      const overlap = next.filter(w=>w.start<=cutoff);
      const phrase = rows=>rows.map(w=>w.text).join(" ");
      if (prior.length && (!overlap.length || shortened(phrase(prior), phrase(overlap)))) {
        // Keep the earlier time-stamped words, never the entire live buffer.
        // New speech and later speaker exclusions still have to apply.
        // Accept local corrections bounded by matching neighbours. Missing
        // context alone is insufficient to erase the rest of the phrase.
        next = prior.slice();
        for (let i=1;i+1<overlap.length;i++) {
          const j = prior.findIndex((w,k)=>Math.abs(w.start-overlap[i].start)<rate*.16 &&
            prior[k-1]?.text===overlap[i-1].text && prior[k+1]?.text===overlap[i+1].text);
          if (j>=0) next[j] = {...prior[j],text:overlap[i].text};
        }
        next.push(...result.rows.filter(w=>w.start>cutoff));
        s.protectedRevisions = (s.protectedRevisions || 0)+1;
      }
    }
    const old = s.draftWords.slice(before.length);
    let cursor = 0;
    s.wordSeq ||= 0;
    for (const word of next) {
      while (cursor<old.length && old[cursor].start<word.start-rate*.12) cursor++;
      const candidate = old[cursor];
      if (candidate && Math.abs(candidate.start-word.start)<=rate*.12 && candidate.text===word.text) {
        word.id = candidate.id;
        cursor++;
      }
      word.id ??= ++s.wordSeq;
    }
    s.draftWords = before.concat(next);
  }

  function trackReading(s, result) {
    const text = result.live_preview?.text;
    const id = result.preview_turn_id;
    s.previousReading = s.activeReading;
    if (result.turns?.length || result.rejected_turns?.length) s.activeReading = null;
    if (!text || !id) return;
    if (s.activeReading?.id === id && shortened(s.activeReading.text,text)) {
      s.preview = {...result.live_preview, text:s.activeReading.text, agreed_words:0};
      return;
    }
    s.activeReading = {id,text};
  }

  function reconcileTurn(s, entry) {
    const {turn, words, ranges, original} = entry;
    if (turn.receipt) return;
    const earliest = Math.round(ranges[0].start*rate);
    const latest = Math.round(ranges.at(-1).end*rate);
    // Retain only local words in this particular turn. A new speaker
    // exclusion invalidates the earlier reading, even after Stop.
    let lo = 0, hi = s.draftWords.length;
    while (lo < hi) {
      const m = Math.floor((lo+hi)/2);
      if (s.draftWords[m].start < earliest) lo=m+1;
      else hi=m;
    }
    const local = [];
    for (let i=lo;i<s.draftWords.length && s.draftWords[i].start<latest;i++) {
      const w = s.draftWords[i];
      if (ranges.some(r=>w.start>=Math.round(r.start*rate) && w.start<Math.round(r.end*rate))) local.push(w);
    }
    const draft = local.map(w=>w.text).join(" ");
    // An untimed preview cannot be redacted reliably. Latch the veto
    // even after the server expires this exclusion from its rolling list.
    entry.redacted ||= (s.exclusions || []).some(([a,b])=>a<latest && b>earliest);
    const raw = entry.redacted ? "" : turn.raw_ctc?.text || "";
    const preview = entry.redacted ? "" : entry.preview || "";
    const alternate = shortened(preview,original) ? preview :
      shortened(draft,original) ? draft : shortened(raw,original) ? raw : "";
    if (alternate && !entry.counted) {
      entry.counted = true;
      s.protectedTurns = (s.protectedTurns || 0)+1;
    }
    if (entry.marker) entry.marker.hidden = !alternate;
    const shown = entry.redacted ? draft : alternate || original;
    if (entry.redacted && entry.marker) {
      entry.marker.hidden = false;
      entry.marker.textContent = "Speaker-filtered draft · local only";
    }
    if (words.textContent !== shown) words.textContent = shown;
    if (alternate) words.title = "Earlier provisional wording · final reading: "+original;
    else words.removeAttribute("title");
  }

  function paintDraft(s) {
    // Reconcile independent clocks by sample position, never by arrival order.
    const count = s.draftWords.length;
    if (classic && s.alternates?.length) {
      // A second recurring voice is a competing hypothesis. Keep it
      // accessible locally, outside confirmed and provisional caller rows.
      let changed = false;
      for (const w of s.draftWords) {
        if (!s.alternates.some(([a,b])=>a<=w.start && w.start<b)) continue;
        (s.heldDraft ||= new Map()).set(w.start,w.text);
        changed = true;
      }
      if (changed) {
        const details = el("alternateDraft");
        details.hidden = false;
        details.lastElementChild.textContent = Array.from(s.heldDraft).sort((a,b)=>a[0]-b[0])
          .map(([,text])=>text).join(" ");
      }
    }
    // Permanently remove excluded words from older windows even when
    // the server's bounded history advances. Reapply to revised words.
    s.draftWords = s.draftWords.filter(w=>!s.exclusions.some(([a,b])=>a<=w.start && w.start<b));
    s.excludedWords = (s.excludedWords || 0)+count-s.draftWords.length;
    let visible = s.draftWords;
    if (classic) {
      for (const entry of s.localReadings || []) reconcileTurn(s,entry);
      visible = remainingWords(s);
      if (s.turns.length || s.finished || !s.preview?.text) visible = displayProvisional(s, visible);
      if (s.preview?.text && !s.finished && !shortened(visible.map(w=>w.text).join(" "),s.preview.text)) return;
    }
    const text = visible.map(w=>w.text).join(" ");
    s.draftText = text;
    const caption = el("micCaption");
    if (caption.textContent !== text) {
      caption.textContent = text;
      s.renders = (s.renders || 0)+1;
      tracePacket(s,"render",{revision:s.lastRevision,words:visible.length,
        first:visible[0]?.id,last:visible.at(-1)?.id});
    }
    el("micDraft").hidden = !text;
    if (text) el("micEmpty").hidden = true;
  }

  function remainingWords(s) {
    return s.draftWords.filter(w=>!(s.committed || []).some(r=>
      w.start >= Math.round(r.start*rate) && w.start < Math.round(r.end*rate)));
  }

  function displayProvisional(s, words) {
    const groups = [];
    for (const word of words) {
      const group = groups.at(-1);
      if (!group || word.start-group.at(-1).start > rate*.95 || word.start-group[0].start > rate*8)
        groups.push([word]);
      else group.push(word);
    }
    const live = !s.finished && groups.length &&
      s.draftThrough-groups.at(-1).at(-1).start < rate*1.25 ? groups.pop() : [];
    const previous = s.localReplies || new Map();
    const next = new Map();
    for (const group of groups) {
      const start = group[0].start;
      let row = previous.get(start);
      if (!row) {
        row = node("article", undefined, "live-turn");
        row.dataset.sample = String(start);
        const top = node("div", undefined, "live-turn-top");
        top.append(node("h3", (start/rate).toFixed(1)+" s"),node("span","Provisional","turn-state"));
        row.append(top,node("p","","words"),node("p","Speaker unconfirmed · local only","turn-reason"));
        const list = el("micTurns");
        const before = Array.from(list.children).find(item=>Number(item.dataset.sample)<start);
        list.insertBefore(row,before || null);
      }
      const line = group.map(w=>w.text).join(" ");
      if (row.children[1].textContent !== line) row.children[1].textContent = line;
      next.set(start,row);
    }
    for (const [start,row] of previous) if (!next.has(start)) row.remove();
    s.localReplies = next;
    if (next.size) el("micEmpty").hidden = true;
    el("micHeldCount").textContent = s.heldCount;
    el("micKeptCount").textContent = s.turns.length+next.size;
    return live;
  }

  async function pump(s) {
    if (s.busy || s !== current || (s.queued < (s.nextBatch || batch) && !s.flushed)) return;
    s.busy = true;
    try {
      while (current === s && (s.queued >= (s.nextBatch || batch) || s.flushed)) {
        const final = s.flushed && !s.queued;
        s.packetDuringPlayback = false;
        let pcm;
        if (!final) {
          const blocks = [];
          let length = 0;
          while (s.queue.length && length + s.queue[0].pcm.length <= maxPacket) {
            if ((targetOnly || adaptive) && length && s.packetDuringPlayback !== s.queue[0].duringPlayback) break;
            const {pcm:part, duringPlayback} = s.queue.shift();
            s.packetDuringPlayback ||= duringPlayback;
            blocks.push(part); length += part.length;
          }
          pcm = new Int16Array(length);
          let offset = 0;
          for (const part of blocks) { pcm.set(part,offset);offset += part.length; }
          s.queued -= length;
        }
        const result = await request(s,final ? "finish" : "audio",pcm?.buffer);
        if (s !== current) return;
        if (s.conversation && s.packetDuringPlayback && result.interruption === 1) {
          window.speechSynthesis?.cancel();
        }
        if (result.retention) showLedger(s,result);
        s.seq++;
        s.nextBatch = Math.min(batch, result.samples_to_endpoint || batch);
        s.acknowledged += pcm?.length || 0;
        s.processed = result.processed;
        if (classic) tracePacket(s,"guard",{seq:s.seq-1,end:s.acknowledged, queued:s.queued,
          turn:result.preview_turn_id, language:result.live_route?.language,
          probe:result.speaker_timing?.probe?.end, reason:result.speaker_timing?.probe?.reason,
          preview:result.live_preview?.text?.length, finals:result.turns?.map(t=>({
            id:t.id, raw:t.raw_ctc?.text?.length, final:t.transcript?.length, language:t.language,
            end:Math.round(t.endpoint_s*rate), verified:!!t.receipt}))});
        s.committed.push(...result.committed);
        s.partial = result.partial;
        s.preview = result.live_preview;
        if (classic) trackReading(s,result);

        s.languagePending = result.live_language_pending;
        s.isolation = result.caller_isolation;
        if ("voice_comparison" in result) s.voiceComparison = result.voice_comparison;
        if (result.speaker_timing) s.speakerTiming = result.speaker_timing;
        if (focus && s.speakerTiming) {
          s.exclusions = result.draft_exclusions || [];
          s.alternates = result.alternate_ranges || [];
          const t = s.speakerTiming;
          if (!t.focus_error && !t.learning && !s.focusStarted) {
            s.focusStarted = true;
            message(t.references ? "Caller focus active. Continue speaking normally."
              : "Listening. Voice learning continues in the background.");
          }
          if (final) {
            s.focusSpans = result.focus_spans || [];
            el("focusReport").hidden = false;
          }
        }
        if (result.voice_hold_reason) {
          const hints = {short: "Latest fragment too brief to check.",
            uncertain: "Uncertain voice match on the latest fragment.",
            competing_voice: "A competing voice was filtered out.",
            other: "The last voice sample did not match.",
            overlap: "Could not verify your voice after separating overlapping speech.",
            playback: "Ignoring assistant playback.",
            timeout: "The last voice check timed out.",
            busy: "The voice checker was busy.",
            unverified: "Low voice match on the latest fragment."};
          const scores = result.voice_hold_scores?.join(" / ");
          if (adaptive || result.voice_hold_reason !== "short" || !s.voiceHint) {
            s.voiceHint = (hints[result.voice_hold_reason] || "Voice check unavailable.") +
              (scores ? " Scores " + scores : "");
          }
        }
        if (adaptive) {
          const cut = result.last_filtered;
          if (!cut || result.turns?.length || result.live_preview?.text) {
            s.filterNotice = "";
          } else if (s.lastFilterEnd !== cut.end_ms) {
            s.lastFilterEnd = cut.end_ms;
            s.filterNotice = "Filtered at " + (cut.end_ms/1000).toFixed(1) + " s. " + s.voiceHint;
            s.noticeUntil = s.samples + 4*rate;
          }
        }
        if (result.attribution) {
          const {decoded, erased} = result.attribution;
          el("micVoiceStatus").title = "Private ASR segments: " + decoded +
            ". Discarded drafts (including enrollment): " + erased + ".";
        }
        s.route = result.live_route;
        if (!corrections && result.silence) paintSilence(result.silence);
        const captureSeconds = (performance.now() - s.captureStartMs) / 1000;
        const kept = result.turns || [];
        const held = result.rejected_turns || [];
        s.turns.push(...kept);

        s.heldCount += held.length;
        if (!corrections) {
          const pause = result.live_pause;
          s.waitingForMore = result.waiting_for_more ?? (pause?.wait_ms > 1000);
          const pace = pause?.pace_wpm || kept.at(-1)?.speech_wpm;
          if (pace) el("micPace").textContent = "About " + pace + " words/min";
          el("micPauseHelp").textContent = s.waitingForMore
            ? "Still listening. You can continue the same reply."
            : "Latest estimate while speaking, excluding pauses.";
          const decisions = [...kept.map(turn => ({turn, held:false})), ...held.map(turn => ({turn, held:true}))];
          decisions.sort((a, b) => a.turn.id - b.turn.id);
          for (const item of decisions) addTurn(s, item.turn, captureSeconds, item.held);
        }
        paint(s,final);
        lag(s);
        if (final) {
          if (focus) await s.draftWork;
          if (s !== current) return;
          s.finished = true;
          if (classic) paintDraft(s);
          if (!s.checkRows.size) release(s);
          current = null;
          button("Start microphone");
          if (focus && (s.draftFailed || s.draftMissed)) message("Recording finished. The live draft may be incomplete.", true);
          else if (focus && s.speakerTiming?.focus_error) message(s.draftText
            ? "Recording finished. Live words remain unverified."
            : "Recording finished. No words recognized. Filter report available.");
          else message(corrections ? "Microphone stopped." : "Recording finished. You can review the replies below.");
          return;
        }
      }
    } catch (error) { abandon(s,error.message || "Connection to the local model was lost.",true); }
    finally { s.busy = false; }
  }
  function showLedger(s,result) {
    const d = result.retention;
    const seconds = n => (n/rate).toFixed(3) + " s";
    const rejected = Object.entries(d.reasons).filter(([key]) =>
      !["verified","unguarded","pending_turn"].includes(key));
    const lines = [
      "Received " + seconds(d.captured) + " · queued " + seconds(s.queued),
      "Settled VAD " + seconds(d.detected) + " · refined ASR input " + seconds(d.ctc),
      "Unsettled " + seconds(d.buffered) + " · raw ring " + seconds(d.retained),
      "Held VAD " + seconds(rejected.reduce((n,[,v])=>n+v,0)) + " · " +
        rejected.map(([k,v])=>k+" "+seconds(v)).join(", "),
      "Latest Silero frame " + (d.probability ?? "cached / unavailable") + " · server " + d.ms + " ms",
      "Sequence gaps " + d.gaps + " · duplicates " + d.duplicates + " · missing capture blocks " + s.missing,
      "Recent intervals [start, end) in 16 kHz samples",
      ...d.ledger.map(([a,b,k])=>a+"–"+b+"  "+k),
      ...d.pending.map(([a,b])=>a+"–"+b+"  provisional"),
      "Review ranges at snapshot · up to 240 ms each side",
      ...d.review.map(([a,b])=>a+"–"+b)
    ];
    const t = result.turns?.at(-1);
    if (t) s.comparison = "Latest kept turn · raw greedy CTC  " + (t.raw_ctc?.text || "—") +
      "\nProcessed  " + t.transcript;
    el("micLedger").textContent = [...lines,s.comparison || ""].join("\n");
  }
  function paintSilence(silence) {
    const list = el("micSilenceRows");
    const seconds = ms => (ms / 1000).toFixed(4) + " s";
    for (const interval of silence.intervals) {
      list.prepend(node("li", seconds(interval.start_ms) + "–" + seconds(interval.end_ms) +
        " · " + interval.duration_ms.toFixed(2) + " ms"));
    }
    while (list.children.length > 100) list.lastElementChild.remove();
    const count = silence.total === 1 ? "1 interval" : silence.total + " intervals";
    const ongoing = silence.ongoing;
    el("micSilenceStatus").textContent = count + (silence.total > list.children.length ? " · Latest 100 shown" : "") +
      (ongoing ? " · Ongoing since " + seconds(ongoing.start_ms) + " (" + ongoing.duration_ms.toFixed(2) + " ms)" : "");
  }
  function lag(s) {
    const waiting = (s.samples - s.acknowledged) / rate;
    const indicator = el("micLag");
    indicator.hidden = waiting < 0.75;
    indicator.textContent = waiting.toFixed(1) + " s of audio still being processed.";
    if (!corrections && el("micAsrEvents").open) paintProcessing(s);
  }
  function paintProcessing(s) {
    const backlogged = (s.samples - s.acknowledged) / rate;
    el("micProcessing").textContent = s.samples
      ? s.processed.toFixed(1) + " s of audio processed · " + backlogged.toFixed(1) + " s waiting to be processed"
      : "Processing time appears after you start recording.";
  }
  function paintProgress(s, final = false) {
    if (corrections) return;
    const indicator = el("micProgress");
    const speaking = el("micSpeaking");
    speaking.textContent = !s.listening || final || s.stopping ? "Not recording" :
      s.samples - s.lastSound < rate * .25 ? "Talking / sound detected" : "Quiet / waiting";
    speaking.dataset.active = String(s.listening && !final && !s.stopping && s.samples - s.lastSound < rate * .25);
    indicator.hidden = !s.listening || final;
    if (indicator.hidden) return;
    const recentSound = s.samples - s.lastSound < rate * .25;
    let status = "Listening for your reply";
    if (s.stopping) status = "Finishing the recording…";
    else if (focus && !s.focusStarted) status = "Listening · checking voices in the background";
    else if (s.samples - s.acknowledged >= rate * .75) status = "Catching up with your audio…";
    else if (s.filterNotice && s.samples < s.noticeUntil && !s.preview?.text) status = s.filterNotice + " Still listening.";
    else if (recentSound) status = "Writing as you speak…";
    else if (s.waitingForMore) status = "Still listening for the rest of your reply…";
    else if (s.preview || s.partial.length || s.samples - s.lastSound < rate * 1.5) status = "Finishing this reply…";
    if (indicator.textContent !== status) indicator.textContent = status;
    indicator.dataset.active = String(!s.stopping && recentSound);
  }
  function take(s,event) {
    if (current !== s) return;
    const offset = event.data.end ? event.data.samples : event.data.offset;
    if (s.retention && offset !== s.samples) {
      s.missing = Math.max(0,Math.ceil((offset-s.samples)/320));
      el("micLedger").textContent = "Capture discontinuity at sample " + s.samples +
        " · missing blocks " + s.missing + " · duplicate or reordered " + Number(offset < s.samples);
      abandon(s,"Capture sequence interrupted. Please repeat the reply.",true);
      return;
    }
    if (event.data.end) { finishCapture(s);return; }
    const part = new Int16Array(event.data.pcm);
    if (s.setup) {
      if (s.checking) return;
      const count = Math.min(part.length, s.setup.length - s.filled);
      s.setup.set(part.subarray(0, count), s.filled);
      s.filled += count;
      el("micLevel").value = Math.min(1,event.data.peak * 3);
      const left = Math.ceil((s.setup.length - s.filled) / rate);
      if (left) { message("Voice setup · speak alone for " + left + " more seconds."); return; }
      s.checking = true;
      message("Checking your voice. Wait before speaking.");
      request(s,"enroll",s.setup.buffer,false).then(result => {
        if (current !== s) return;
        if (!result.reference_ready) throw Error("Voice setup failed.");
        s.setup = null;
        s.callerReady = true;
        updateVoiceStatus(s);
        stage("Listening", "listening");
        message("Ready. Speak naturally, then pause after each reply.");
      }).catch(error => { if (current === s) abandon(s,error.message,true); });
      return;
    }
    if (s.captureStartMs === undefined) s.captureStartMs = performance.now() - part.length / rate * 1000;
    s.queue.push({pcm:part, duringPlayback:!!((targetOnly || s.conversation) && window.speechSynthesis?.speaking)});
    s.queued += part.length;s.samples += part.length;
    queueDraft(s, part);
    if (event.data.peak >= .018) s.lastSound = s.samples;
    el("micLevel").value = Math.min(1,event.data.peak * 3);
    el("micClock").textContent = (s.samples / rate).toFixed(1);
    lag(s);
    paintProgress(s);
    if (s.queued > 45 * rate && !s.stopping) {
      stop(s,"The processor is behind. Capture stopped; finishing the queued audio.");
    }
    pump(s);
  }
  function finishCapture(s) {
    if (s !== current || s.flushed) return;
    s.flushed = true;
    queueDraft(s);
    freeDevice(s);
    pump(s);
  }
  function stop(s, text = "Microphone off. Finishing the last words…") {
    if (s.setup || !s.listening) { abandon(s,"Microphone setup cancelled.",false);return; }
    if (s.stopping) return;
    s.stopping = true;
    message(text);button("Finishing…",false,true);
    if (!corrections) stage("Finishing", "waiting");
    paintProgress(s);
    s.node.port.postMessage("stop");
    s.media.getTracks().forEach(track => track.stop());
    // A delayed worklet may still own a partial block. Never report a clean
    // finish before its ordered end acknowledgement in retention mode.
    s.drainTimer = setTimeout(()=>{
      if (!s.retention) finishCapture(s);
      else if (!s.flushed && current === s)
        abandon(s,"Capture did not confirm the final samples. Please repeat the reply.",true);
    },s.retention ? 10000 : 1000);
  }
  async function begin() {
    if (!hosted) { location.assign("http://127.0.0.1:17863/#microphone");return; }
    if (focus) el("focusReport").hidden = true;
    const mode = corrections ? "off" : el("micSpeechCheck").value;
    const detectLanguage = corrections || el("micLanguageDetection").checked;
    const isolatedTrial = detectLanguage && mode === "isolate";
    const s = {id:crypto.randomUUID(),seq:0,queue:[],queued:0,checkRows:new Map(),
      retention:!corrections && !!el("micRetention")?.checked, missing:0,
      detectLanguage, isolatedTrial, speechMode:detectLanguage ? (mode === "original" || isolatedTrial ? "guard" : mode) : "off",
      observe:detectLanguage && mode === "observe",
      conversation:detectLanguage && mode === "original",
      draftSeq:0,draftWords:[],draftQueue:[],draftSamples:0,exclusions:[],
      samples:0,acknowledged:0,lastSound:-Infinity,processed:0,committed:[],partial:[],turns:[],
      heldCount:0,callerReady:false,route:null,preview:undefined};
    if (s.conversation && (targetOnly || el("dialogueForm")?.dataset.firstReply === "on")) {
      el("dialogueReset").click();
      el("dialogueForm").closest("details").open = true;
      window.speechSynthesis?.getVoices();
    }
    el("micTurns").replaceChildren();
    if (languageTest) window.dispatchEvent(new Event("language-test-start"));
    if (classic) {
      el("alternateDraft").hidden = true;
      el("alternateDraft").lastElementChild.textContent = "";
    }
    if (!corrections) {
      displayedSession = s;
      if (el("micLedger")) el("micLedger").textContent = "";
      el("micSilenceRows").replaceChildren();
      el("micSilenceStatus").textContent = "Waiting for audio…";
      stage("Starting", "waiting");
    }
    current = s;
    button("Cancel");
    el("micClock").textContent = "0.0";el("micLag").hidden = true;
    el("micLevel").value = 0;
    paint(s);
    message("Loading SraVaani on this laptop…");
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
        throw Error("Open the local player in Microsoft Edge or Chrome to use the microphone.");
      }
      s.ctx = new AudioContext();
      await s.ctx.resume();
      if (s !== current) return;
      const ready = await request(s,"start");
      if (s !== current) { release(s); return; }
      if (ready.setup_required) {
        window.speechSynthesis?.cancel();
        s.setup = new Int16Array(7 * rate);
        s.filled = 0;
      }
      showAsrEvents(s, ready.events_url);
      await s.ctx.audioWorklet.addModule("/mic-worklet.js");
      if (s !== current) return;
      message("Allow microphone access when the browser asks.");
      const askedAt = performance.now();
      const media = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,
        noiseSuppression:true,autoGainControl:false}});
      if (s !== current) { media.getTracks().forEach(track=>track.stop());return; }
      s.media = media;
      if (performance.now() - askedAt > 60000) {
        const refreshed = await request(s,"start");
        if (s !== current) { release(s);return; }
        showAsrEvents(s, refreshed.events_url);
      }
      s.source = s.ctx.createMediaStreamSource(media);
      s.node = new AudioWorkletNode(s.ctx,"local-microphone",{numberOfOutputs:1,outputChannelCount:[1]});
      s.node.port.onmessage = event=>take(s,event);
      s.node.onprocessorerror = ()=>abandon(s,"Microphone processing was interrupted. Start again.",true);
      // The worklet's output is silent; connecting it keeps the capture clock running.
      s.source.connect(s.node).connect(s.ctx.destination);
      media.getAudioTracks()[0].addEventListener("ended",()=>{if (s === current) stop(s);});
      s.listening = true;
      button("Stop microphone",true);
      if (!corrections) {
        stage("Listening", "listening");
        el("micEmpty").hidden = true;
        paintProgress(s);
      }
      if (s.setup) {
        stage("Voice setup", "waiting");
        message("Speak alone for 7 seconds.");
      } else message(focus ? "Listening. Speak naturally."
                           : "Speak naturally, then pause to finish your reply.");
    } catch (error) {
      let reason = error.message;
      if (error.name === "NotAllowedError") reason = "Microphone access was denied. Allow it in your browser’s site settings and try again.";
      if (error.name === "NotFoundError") reason = "No microphone was found. Connect one and try again.";
      if (error.name === "NotReadableError") reason = "The microphone is unavailable. Check the input device and try again.";
      abandon(s,reason || "Could not start the microphone.",true);
    }
  }
  if (!corrections) {
    if (targetOnly || adaptive) updateModeControls();
    el("micMode").onclick = ()=>mode(true);
    el("micLanguageDetection").onchange = updateModeControls;
    el("micSpeechCheck").onchange = updateModeControls;
    el("replayMode").onclick = ()=>mode(false);
    el("micTimeline").addEventListener("toggle", () => {
      if (el("micTimeline").open && displayedSession) paintTimeline(displayedSession);
    });
    el("micAsrEvents").addEventListener("toggle", () => {
      if (el("micAsrEvents").open && displayedSession) {
        paintLanguageScore(displayedSession);
        paintProcessing(displayedSession);
      }
    });
    el("micDownloadTurn").onclick = () => {
      if (!downloadTurn) return;
      const blob = new Blob([JSON.stringify(downloadTurn, null, 2) + "\n"], {type:"application/json"});
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "asr-turn-" + downloadTurn.transcription.turn_id + ".json";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
  }
  if (focus) el("focusReport").onclick = () => {
    const s = displayedSession;
    if (!s?.finished) return;
    const report = {sample_rate:rate, recorded_samples:s.samples, totals:s.speakerTiming,
      progress:s.progress, expired_events:s.expiredEvents || 0, renders:s.renders || 0,
      excluded_words:s.excludedWords || 0, stale:s.stale || 0,
      draft:{processed_samples:s.draftThrough || 0, first_display_ms:s.firstDraftMs ?? null,
             last_word_sample:s.lastWordSample ?? null, packets:s.draftSeq,
             missing_samples:Math.max(s.draftMissed||0,s.samples-(s.draftThrough||0)),
             failed:!!s.draftFailed, visible_words:classic ? remainingWords(s).length : s.draftWords.length,
             local_provisional_replies:s.localReplies?.size || 0,
             revision_word_decreases:s.revisedAway || 0,
             protected_revisions:s.protectedRevisions || 0,
             protected_turns:s.protectedTurns || 0},
      note:"Passed duration applies only to the caller filter. Live words are separate. Last 128 checked spans after opening. No audio or text.",
      spans:s.focusSpans, turns:s.turns.map(t=>({id:t.id,end_s:t.endpoint_s,
        status:t.speaker?.status,verified:!!t.receipt}))};
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
    link.download = "caller-focus.json";
    link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),1000);
  };
  el("micToggle").onclick = ()=>current ? stop(current) : begin();
  if (!hosted) {
    el("micFileHelp").hidden = false;el("micStatus").hidden = true;button("Open live player");
  }
  window.addEventListener("pagehide",()=>{eventSource?.close();if (current) { freeDevice(current); release(current); }});
  if (languageTest) {
    document.title = "Language switch test · SraVaani";
    document.querySelector("h1").textContent = "Language switch test";
    document.querySelector(".intro").textContent = "Speak Hindi, Bengali or English. Pause between turns to compare the results.";
    el("micSpeechCheck").value = "off";
    el("micLanguageDetection").checked = true;
    el("mixPanel").hidden = false;
    el("mixMeter").append(el("micLevel"));
    el("micView").prepend(el("mixPanel"));
    updateModeControls();
  }
  if (languageTest || location.hash === "#microphone") mode(true);
})();
