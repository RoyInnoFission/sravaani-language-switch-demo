"use strict";
(() => {
  const corrections = document.body.hasAttribute("data-corrections");
  const hosted = location.origin === "http://127.0.0.1:17863" ||
    (corrections && location.origin === "http://127.0.0.1:17865");
  const rate = 16000;
  const batch = 2560; // 160 ms, shortened near a pending turn endpoint.
  const maxPacket = 61440; // Drain queued audio when the CPU is catching up.
  let current = null;

  function message(text, error = false) {
    el("micStatus").textContent = text;
    el("micStatus").dataset.error = String(error);
  }
  function button(label, busy = false, disabled = false) {
    el("micButtonText").textContent = label;
    el("micToggle").classList.toggle("recording", busy);
    el("micToggle").disabled = disabled;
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
    el("modeStatus").textContent = live ? "Local microphone" : "Offline replay";
    if (!live) drawWave();
  }

  async function request(s, action, body, retry = true) {
    let response;
    const options = {method:"POST",headers:{"X-Stream-Id":s.id, "X-Sequence":String(s.seq),
      "Content-Type":"application/octet-stream"},
      body,signal:AbortSignal.timeout(action === "start" || action === "prepare" ? 120000 : 60000)};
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
    s.media?.getTracks().forEach(track => track.stop());
    if (s.node) { s.node.port.onmessage = null; s.node.disconnect(); }
    s.source?.disconnect();
    if (s.ctx && s.ctx.state !== "closed") s.ctx.close().catch(()=>{});
    el("micLevel").value = 0;
  }
  function abandon(s, reason, error) {
    if (current !== s) return;
    current = null;
    freeDevice(s);
    s.queue.length = 0;
    release(s);
    button("Start microphone");
    message(reason,error);
    el("micStage").textContent = "Stopped";
    if (!corrections && !s.partial.length && !s.committed.length) {
      el("micCaption").textContent = "Microphone off.";
      el("micLang").textContent = "—";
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
    const rows = s.committed.concat(s.partial);
    const last = rows.at(-1);
    const lang = last?.language;
    el("micLang").dataset.lang = lang || "";
    el("micLang").replaceChildren(node("i"),node("span",names[lang] || "Waiting for speech"));
    if (lang) el("micLang").append(node("small",nativeNames[lang]));
    el("micCaption").lang = lang || "en";
    el("micCaption").textContent = last?.text || (final ? "No words decoded." : "Listening for speech…");
    const history = el("micRows");
    const follow = history.scrollHeight - history.scrollTop - history.clientHeight < 20;
    history.replaceChildren();
    for (const row of rows) {
      const div = node("div",undefined,"mic-row " + row.language);
      div.append(node("span",names[row.language] + " · " + row.start.toFixed(2) + "–" + row.end.toFixed(2) + " s","stamp"));
      const words = node("p",row.text || "…","words"); words.lang = row.language;
      div.append(words);history.append(div);
    }
    if (follow) history.scrollTop = history.scrollHeight;
    const switches = el("micSwitches");
    switches.replaceChildren();
    let prior = rows[0]?.language;
    for (const row of rows) {
      if (row.language !== prior) {
        const change = node("p",undefined,"mic-change");
        change.append(node("span",row.start.toFixed(2) + " s","stamp"),
          node("span",names[prior] + " → " + names[row.language]));
        switches.append(change);
      }
      prior = row.language;
    }
    if (!switches.children.length) switches.append(node("p","No switch detected.","empty"));
    el("micStage").textContent = final ? "Final" : "Updating";
    const live = s.route;
    el("micRoute").textContent = live?.language ?
      "Live route · " + names[live.language] + " · " + describe(live) :
      (s.turns.length ? "" : "Waiting for the first words…");
  }

  function describe(turn) {
    const parts = ["bn", "hi", "en"].map(lang => names[lang] + " " + turn.percent[lang] + "% (" + turn.counts[lang] + ")");
    if (turn.counts.unknown) parts.push("Unassigned " + turn.percent.unknown + "% (" + turn.counts.unknown + ")");
    if (turn.leader) parts.push(names[turn.leader] + " score " + turn.score_pct + "% · switch threshold " +
      turn.threshold_pct + "% · " + (turn.decisive ? "threshold met" : "close result"));
    if (turn.words) parts.push(turn.conditioned_spans ? "Language-specific decoding on matching spans" : "Multilingual decoding");
    return parts.join(" · ");
  }

  function addTurn(turn, captureSeconds) {
    if (corrections) return;
    window.dispatchEvent(new CustomEvent("mic-turn-final", {detail:turn}));
    const row = node("div", undefined, "mic-row");
    row.append(node("strong", "Turn " + turn.id + " · " + (names[turn.language] || "Language undetermined")),
      node("p", turn.transcript), node("small", describe(turn)));
    if (turn.roman_bangla) row.append(node("p", "Roman Bangla · " + turn.roman_bangla));
    for (const edit of turn.name_corrections || []) {
      row.append(node("small", "Doctor directory correction · " + edit.before + " → " + edit.after));
    }
    if (turn.last_speech_s != null && Number.isFinite(captureSeconds)) {
      const delay = Math.max(0, captureSeconds - turn.last_speech_s);
      row.append(node("p", "Final received " + delay.toFixed(2) + " s after detected speech."));
    }
    el("micTurns").prepend(row);
  }

  async function pump(s) {
    if (s.busy || s !== current || (s.queued < (s.nextBatch || batch) && !s.flushed)) return;
    s.busy = true;
    try {
      while (current === s && (s.queued >= (s.nextBatch || batch) || s.flushed)) {
        const final = s.flushed && !s.queued;
        let pcm;
        if (!final) {
          const blocks = [];
          let length = 0;
          while (s.queue.length && length + s.queue[0].length <= maxPacket) {
            const part = s.queue.shift();
            blocks.push(part); length += part.length;
          }
          pcm = new Int16Array(length);
          let offset = 0;
          for (const part of blocks) { pcm.set(part,offset);offset += part.length; }
          s.queued -= length;
        }
        const result = await request(s,final ? "finish" : "audio",pcm?.buffer);
        if (s !== current) return;
        s.seq++;
        s.nextBatch = Math.min(batch, result.samples_to_endpoint || batch);
        s.processed = result.processed;
        s.committed.push(...result.committed);
        s.partial = result.partial;
        s.route = result.live_route;
        const captureSeconds = (performance.now() - s.captureStartMs) / 1000;
        for (const turn of result.turns || []) { s.turns.push(turn); addTurn(turn, captureSeconds); }
        paint(s,final);
        lag(s);
        if (final) {
          current = null;
          button("Start microphone");
          message(corrections ? "Microphone stopped." : "Microphone stopped. The transcript is final.");
          return;
        }
      }
    } catch (error) { abandon(s,error.message || "Connection to the local model was lost.",true); }
    finally { s.busy = false; }
  }
  function lag(s) {
    el("micLag").textContent = s.processed.toFixed(1) + " s transcribed · " +
      Math.max(0,s.samples / rate - s.processed).toFixed(1) + " s behind mic";
  }
  function take(s,event) {
    if (current !== s) return;
    if (event.data.end) { finishCapture(s);return; }
    const part = new Int16Array(event.data.pcm);
    if (s.captureStartMs === undefined) s.captureStartMs = performance.now() - part.length / rate * 1000;
    s.queue.push(part);s.queued += part.length;s.samples += part.length;
    el("micLevel").value = Math.min(1,event.data.peak * 3);
    el("micClock").textContent = (s.samples / rate).toFixed(1);
    lag(s);
    if (s.queued > 45 * rate && !s.stopping) {
      stop(s,"The processor is behind. Capture stopped; finishing the queued audio.");
    }
    pump(s);
  }
  function finishCapture(s) {
    if (s !== current || s.flushed) return;
    s.flushed = true;
    freeDevice(s);
    pump(s);
  }
  function stop(s, text = "Microphone off. Finishing the last words…") {
    if (!s.listening) { abandon(s,"Microphone setup cancelled.",false);return; }
    if (s.stopping) return;
    s.stopping = true;
    message(text);button("Finishing…",false,true);
    s.node.port.postMessage("stop");
    s.media.getTracks().forEach(track => track.stop());
    setTimeout(()=>finishCapture(s),1000);
  }
  async function begin() {
    if (!hosted) { location.assign("http://127.0.0.1:17863/#microphone");return; }
    const s = {id:crypto.randomUUID(),seq:0,queue:[],queued:0,
      samples:0,processed:0,committed:[],partial:[],turns:[],route:null};
    el("micTurns").replaceChildren();
    current = s;
    button("Cancel");
    el("micClock").textContent = "0.0";el("micLag").textContent = "";
    el("micLevel").value = 0;
    paint(s);el("micCaption").textContent = "Preparing the microphone…";
    message("Loading SraVaani on this laptop…");
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
        throw Error("Open the local player in Microsoft Edge or Chrome to use the microphone.");
      }
      s.ctx = new AudioContext();
      await s.ctx.resume();
      if (s !== current) return;
      await request(s,"start");
      if (s !== current) { release(s); return; }
      await s.ctx.audioWorklet.addModule("/mic-worklet.js");
      if (s !== current) return;
      message("Allow microphone access when the browser asks.");
      const askedAt = performance.now();
      const media = await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true,
        noiseSuppression:true,autoGainControl:false}});
      if (s !== current) { media.getTracks().forEach(track=>track.stop());return; }
      s.media = media;
      if (performance.now() - askedAt > 60000) {
        await request(s,"start");
        if (s !== current) { release(s);return; }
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
      el("micCaption").textContent = "Listening for speech…";
      message("Listening for Hindi, Bengali and English.");
    } catch (error) {
      let reason = error.message;
      if (error.name === "NotAllowedError") reason = "Microphone access was denied. Allow it in your browser’s site settings and try again.";
      if (error.name === "NotFoundError") reason = "No microphone was found. Connect one and try again.";
      if (error.name === "NotReadableError") reason = "The microphone is unavailable. Check the input device and try again.";
      abandon(s,reason || "Could not start the microphone.",true);
    }
  }
  if (!corrections) {
    el("micMode").onclick = ()=>mode(true);
    el("replayMode").onclick = ()=>mode(false);
  }
  el("micToggle").onclick = ()=>current ? stop(current) : begin();
  if (!hosted) {
    el("micFileHelp").hidden = false;el("micStatus").hidden = true;button("Open live player");
  }
  window.addEventListener("pagehide",()=>{if (current) { freeDevice(current); release(current); }});
  if (location.hash === "#microphone") mode(true);
})();
