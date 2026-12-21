(() => {
  const form = document.getElementById("dialogueForm");
  if (!form || location.origin !== "http://127.0.0.1:17863") return;
  const log = document.getElementById("dialogueLog");
  const field = document.getElementById("dialogueText");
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
      log.prepend(row);
      const res = await fetch("/api/dialogue", {method:"POST", headers:{
        "Content-Type":"application/json", "X-Stream-Id":current.id, "X-Sequence":String(current.seq)},
        body:JSON.stringify({text, route})});
      const data = await res.json();
      if (!res.ok) throw Error(data.error || "Reply failed.");
      current.seq++;
      if (chat !== current) return;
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
