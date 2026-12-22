(() => {
  const form = document.getElementById("dialogueForm");
  if (!form || location.origin !== "http://127.0.0.1:17863") return;
  const log = document.getElementById("dialogueLog");
  const field = document.getElementById("dialogueText");
  const test = document.body.classList.contains("language-test");
  const output = document.getElementById("mixJson");
  const status = document.getElementById("mixStatus");
  const turns = document.getElementById("mixTurn");
  const copy = document.getElementById("mixCopy");
  const results = [];
  function showMix(item) {
    status.textContent = item.label;
    output.textContent = JSON.stringify({current_turn_asr:item.mix}, null, 2);
    output.scrollTop = 0;
    copy.textContent = "Copy JSON";
  }
  if (test) {
    const sample = {total_words:20, word_counts:{hi:17,bn:2,en:1,unknown:0},
      word_percent:{hi:85,bn:10,en:5,unknown:0}, score_pct:85,
      previous_language:null, detected_language:"hi", language_changed:false, reply_language:"hi"};
    showMix({mix:sample, label:"Example · Your first turn will replace this sample."});
    turns.onchange = () => showMix(results[turns.selectedIndex]);
    window.addEventListener("language-test-start", () => {
      chat = conversation();
      results.length = 0;
      turns.replaceChildren();
      turns.hidden = true;
      output.textContent = JSON.stringify({current_turn_asr:null}, null, 2);
      status.textContent = "Waiting for your first completed turn…";
      copy.disabled = true;
    });
  }
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(output.textContent);
      copy.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(output);
      copy.textContent = "Use Ctrl+C";
    }
  };
  const strict = form.dataset.targetOnly === "on";
  const adaptive = form.dataset.adaptive === "on";
  if (strict || adaptive) {
    field.hidden = true;
    form.querySelector("label").hidden = true;
    form.querySelector("button").hidden = true;
  }
  function conversation() {
    return {id:crypto.randomUUID(), seq:0, chain:Promise.resolve()};
  }
  let chat = conversation();
  function submit(text, route) {
    if (adaptive && !(route?.receipt && route.speaker?.accepted && route.speaker?.voice_match)) return;
    if (strict && !(route?.receipt && route.speaker?.voice_match && route.speaker.reference_ready && route.speaker.accepted)) return;
    const current = chat;
    current.chain = current.chain.then(async () => {
      if (chat !== current) return;
      const row = document.createElement("p");
      row.textContent = "Processing turn…";
      if (!test) log.prepend(row);
      const res = await fetch("/api/dialogue", {method:"POST", headers:{
        "Content-Type":"application/json", "X-Stream-Id":current.id, "X-Sequence":String(current.seq)},
        body:JSON.stringify({text, route, preview_only:test})});
      const data = await res.json();
      if (!res.ok) throw Error(data.error || "Reply failed.");
      current.seq++;
      if (chat !== current) return;
      if (data.current_turn_asr) {
        const mix = data.current_turn_asr;
        if (test) {
          const change = mix.language_changed ? names[mix.previous_language] + " → " : "";
          const label = data.reply || change + (names[mix.detected_language] || "Undecided") +
            " · " + mix.total_words + " words · Reply in " + names[mix.reply_language];
          results.unshift({mix, label});
          turns.prepend(new Option("Turn " + route.id));
          if (results.length > 100) { results.pop(); turns.lastElementChild.remove(); }
          turns.selectedIndex = 0;
          turns.hidden = false;
          copy.disabled = false;
          showMix(results[0]);
          return;
        }
        const json = document.createElement("pre");
        json.className = "dialogue-mix";
        json.textContent = JSON.stringify({current_turn_asr:mix}, null, 2);
        row.after(json);
      }
      row.lang = data.language;
      row.textContent = data.reply;
      log.querySelectorAll(".replyChoices").forEach(group => group.remove());
      if (!strict && !adaptive && (data.action === "ask" || data.action === "waiting")) {
        const choices = document.createElement("span");
        for (const [name, value] of [["বাংলা","Bengali"],["हिन्दी","Hindi"],["English","English"]]) {
          const button = document.createElement("button");
          button.textContent = name;
          button.onclick = () => { choices.remove(); submit(value); };
          choices.append(" ", button);
        }
        choices.className = "replyChoices";
        row.append(choices);
      }
      if ("speechSynthesis" in window) {
        const read = document.createElement("button");
        read.textContent = "Read aloud";
        read.onclick = () => {
          const speech = new SpeechSynthesisUtterance(data.reply);
          speech.lang = {bn:"bn-IN",hi:"hi-IN",en:"en-IN"}[data.language];
          speechSynthesis.cancel();
          speechSynthesis.speak(speech);
        };
        row.append(" ",read);
        if (route && (strict || form.dataset.firstReply === "on")) {
          const voice = speechSynthesis.getVoices().find(v =>
            v.localService && v.lang.split(/[-_]/)[0] === data.language);
          if (voice) {
            const utterance = new SpeechSynthesisUtterance(data.reply);
            utterance.voice = voice;
            utterance.lang = voice.lang;
            speechSynthesis.speak(utterance);
          }
        }
      }
    }).catch(error => {
      if (chat === current) {
        if (test) { status.textContent = "JSON unavailable · " + error.message; return; }
        log.firstElementChild.textContent = error.message;
        field.value = text;
      }
    });
  }
  form.onsubmit = event => {
    event.preventDefault();
    const text = field.value.trim();
    if (text) { field.value = ""; submit(text); }
  };
  window.addEventListener("mic-turn-final", event => submit(event.detail.transcript,event.detail));
  document.getElementById("dialogueReset").onclick = () => {
    chat = conversation();
    window.speechSynthesis?.cancel();
    log.replaceChildren();
    field.value = "";
  };
})();
