"use strict";
const clips = JSON.parse(document.getElementById("recordings").textContent);
const el = id => document.getElementById(id);
const audio = el("audio");
const names = {bn: "Bengali", hi: "Hindi", en: "English"};
const nativeNames = {bn: "বাংলা", hi: "हिन्दी", en: "English"};
const fmt = seconds => seconds.toFixed(3);
let clip, route, activeIndex = -2, frame = 0, pendingSeek = null;

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content !== undefined) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function populateRecordings() {
  const ordered = [...clips].sort((a, b) => Number(a.speaker) - Number(b.speaker));
  for (const [kind, label] of [["mixed", "Mixed-language recordings"], ["control", "Single-language controls"]]) {
    const group = node("optgroup");
    group.label = label;
    const seen = new Map();
    for (const c of ordered.filter(c => c.kind === kind)) {
      const index = (seen.get(c.speaker) || 0) + 1;
      seen.set(c.speaker, index);
      const title = c.quote || (names[c.initial] + " control " + index);
      group.append(new Option("Speaker " + c.speaker + " · " + title, c.id));
    }
    el("recording").append(group);
  }
  el("recording").value = clips.find(c => c.speaker === "188" && c.kind === "mixed").id;
}

function chooseClip() {
  audio.pause();
  pendingSeek = null;
  clip = clips.find(c => c.id === el("recording").value);
  el("error").hidden = true;
  el("duration").textContent = fmt(clip.duration);
  el("seek").max = clip.duration;
  el("source").textContent = clip.source;
  el("source").lang = clip.initial;
  audio.src = "data:audio/wav;base64," + clip.audio;
  audio.load();
  audio.playbackRate = Number(el("speed").value);
  chooseRoute();
}

function referenceSpans() {
  let language = clip.initial, start = 0;
  const spans = [];
  for (const change of clip.references) {
    spans.push({language, start_s: start, end_s: change.at});
    language = change.to;
    start = change.at;
  }
  spans.push({language, start_s: start, end_s: clip.duration});
  return spans;
}

function setTrack(track, spans) {
  track.replaceChildren();
  for (const span of spans) {
    const part = node("span", names[span.language] || "?", "block " + span.language);
    part.style.left = (100 * span.start_s / clip.duration) + "%";
    part.style.width = (100 * (span.end_s - span.start_s) / clip.duration) + "%";
    const desc = part.textContent + " · " + fmt(span.start_s) + "–" + fmt(span.end_s) + " s";
    part.title = desc;
    part.setAttribute("aria-label", desc);
    if ((span.end_s - span.start_s) / clip.duration < 0.09) part.textContent = span.language.toUpperCase();
    track.append(part);
  }
}

function drawWave() {
  const canvas = el("wave");
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.strokeStyle = "#537166";
  ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  const count = Math.min(clip.peaks.length, Math.max(1, Math.floor(w / 3)));
  for (let i = 0; i < count; i++) {
    const index = Math.floor(i * clip.peaks.length / count);
    const stop = Math.floor((i + 1) * clip.peaks.length / count);
    const peak = Math.max(...clip.peaks.slice(index, stop)) / 255;
    const t = (i + 0.5) * clip.duration / count;
    const span = route.spans.find(s => s.start_s <= t && t < s.end_s);
    ctx.fillStyle = span ? ({bn:"#99dec3", hi:"#ffca88", en:"#a7caff"}[span.language] || "#a2b5ad") : "#7c968a";
    const height = Math.max(2, Math.sqrt(peak) * h * 0.88);
    ctx.fillRect(i * w / count, (h - height) / 2, Math.max(1, w / count - 1), height);
  }
}

function drawTranscript() {
  const list = el("transcript");
  list.replaceChildren();
  el("spanCount").textContent = route.spans.length + (route.spans.length === 1 ? " segment" : " segments");
  for (const span of route.spans) {
    const button = node("button", undefined, "segment " + span.language);
    button.type = "button";
    button.title = "Play from " + fmt(span.start_s) + " s";
    const meta = node("span", undefined, "segment-top");
    meta.append(node("span", names[span.language] || "Unknown", "tag"),
      node("span", fmt(span.start_s) + "–" + fmt(span.end_s) + " s", "stamp"));
    const words = node("span", span.text || "(No text decoded)", "words");
    words.lang = span.language;
    button.append(meta, words);
    button.addEventListener("click", () => jump(span.start_s, true));
    list.append(button);
  }
}

function timeCell(time, label) {
  const td = node("td");
  if (time === null) td.textContent = "—";
  else {
    const b = node("button", fmt(time), "time-link");
    b.title = "Play from " + label + " at " + fmt(time) + " seconds";
    b.ariaLabel = b.title;
    b.onclick = () => jump(time, true);
    td.append(b);
  }
  return td;
}

function drawSwitches() {
  const container = el("switches");
  container.replaceChildren();
  const rows = route.checks.map(check => ({
    from: check.from, to: check.to, expected: check.reference_s, actual: check.predicted_s,
    matched: check.within_half_second
  }));
  for (const change of route.changes) {
    if (!rows.some(r => r.from === change.from && r.to === change.to && r.actual === change.boundary_s)) {
      rows.push({from: change.from, to: change.to, expected: null, actual: change.boundary_s, matched: false});
    }
  }
  if (!rows.length) {
    container.append(node("p", "No reference or detected switches in this recording.", "empty"));
    return;
  }
  rows.sort((a,b) => (a.expected ?? a.actual) - (b.expected ?? b.actual));
  const table = node("table", undefined, "switch-list");
  const head = table.createTHead().insertRow();
  for (const name of ["Language change", "Marked time", "Detected time", "Timing"]) head.append(node("th", name));
  const body = table.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    tr.append(node("td", names[r.from] + " → " + names[r.to]), timeCell(r.expected,"reference"), timeCell(r.actual,"detection"));
    let status;
    if (r.expected === null) status = "Extra";
    else if (r.actual === null) status = "Missed";
    else {
      const ms = Math.round((r.actual - r.expected) * 1000);
      status = ms === 0 ? "On time" : Math.abs(ms) + " ms " + (ms > 0 ? "late" : "early");
    }
    tr.append(node("td", status, r.matched ? "good" : "bad"));
  }
  container.append(table);
}

function chooseRoute() {
  route = clip.models[el("model").value];
  activeIndex = -2;
  setTrack(el("detectedTrack"), route.spans);
  setTrack(el("refTrack"), referenceSpans());
  el("axis").replaceChildren();
  for (let i=0; i<=4; i++) {
    const tick = node("span", (clip.duration * i / 4).toFixed(2) + "s");
    tick.style.left = i * 25 + "%";
    el("axis").append(tick);
  }
  drawTranscript();
  drawSwitches();
  drawWave();
  sync();
}

function sync() {
  const t = Math.min(clip.duration, pendingSeek ?? audio.currentTime);
  const pos = (100 * t / clip.duration) + "%";
  el("seek").value = t;
  el("seek").setAttribute("aria-valuetext", fmt(t) + " seconds");
  el("elapsed").textContent = fmt(t);
  el("waveNeedle").style.left = pos;
  el("detectedTrack").style.setProperty("--pos", pos);
  el("refTrack").style.setProperty("--pos", pos);
  const lookupTime = Math.min(t, clip.duration - 1e-7);
  const index = route.spans.findIndex(s => s.start_s <= lookupTime && lookupTime < s.end_s);
  if (index === activeIndex) return;
  activeIndex = index;
  const language = index >= 0 ? route.spans[index].language : "";
  el("caption").textContent = index >= 0 ? (route.spans[index].text || "(No text decoded)") : "—";
  el("caption").lang = language || "en";
  const current = el("nowLang");
  current.dataset.lang = language;
  current.replaceChildren(node("i"), node("span", names[language] || "No decoded span"));
  if (nativeNames[language]) {
    const local = node("small", nativeNames[language]);
    local.lang = language; current.append(local);
  }
  Array.from(el("transcript").children).forEach((b, i) => {
    b.classList.toggle("active", i === index);
    if (i === index) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
  });
}

function animate() {
  sync();
  frame = audio.paused || audio.ended ? 0 : requestAnimationFrame(animate);
}

function setPlayLabel() {
  const playing = !audio.paused && !audio.ended;
  el("play").classList.toggle("playing", playing);
  el("play").ariaLabel = playing ? "Pause recording" : "Play recording";
  el("playText").textContent = playing ? "Pause" : audio.ended ? "Replay" : "Play";
}

function playbackState() {
  setPlayLabel();
  cancelAnimationFrame(frame);
  animate();
}

async function start() {
  try { await audio.play(); }
  catch (error) { if (error.name !== "AbortError") showError("Playback failed. Please try Play again or open this file in Edge or Chrome."); }
}
function showError(message) { el("error").textContent = message; el("error").hidden = false; }
function jump(time, play = false) {
  const target = Math.min(clip.duration, Math.max(0,time));
  if (audio.readyState >= 1) { pendingSeek = null; audio.currentTime = target; }
  else pendingSeek = target;
  sync();
  if (play) start();
}
function togglePlay() {
  if (audio.paused || audio.ended) { if (audio.ended) jump(0); start(); }
  else audio.pause();
}

el("play").onclick = togglePlay;
el("recording").onchange = chooseClip;
el("model").onchange = chooseRoute;
el("seek").oninput = e => jump(Number(e.target.value));
el("restart").onclick = () => jump(0);
el("loop").onclick = () => { audio.loop = !audio.loop; el("loop").setAttribute("aria-pressed",String(audio.loop)); };
el("speed").onchange = e => { audio.playbackRate = Number(e.target.value); };
for (const track of [el("detectedTrack"),el("refTrack")]) {
  track.onclick = e => {
    const box = track.getBoundingClientRect();
    jump(clip.duration * (e.clientX - box.left) / box.width);
  };
}
el("seek").onkeydown = e => {
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault(); jump(audio.currentTime + (e.key === "ArrowLeft" ? -0.05 : 0.05));
  }
};
document.addEventListener("keydown", e => {
  if (!el("replayView").hidden && e.code === "Space" && e.target === document.body && !e.repeat) { e.preventDefault(); togglePlay(); }
});
for (const event of ["play","pause","ended"]) audio.addEventListener(event, playbackState);
for (const event of ["timeupdate","seeked"]) audio.addEventListener(event, sync);
audio.addEventListener("seeked", setPlayLabel);
audio.addEventListener("loadedmetadata", () => { if (pendingSeek !== null) jump(pendingSeek); setPlayLabel(); sync(); });
audio.addEventListener("error", () => showError("This recording could not be loaded."));
window.addEventListener("resize", drawWave);
populateRecordings();
chooseClip();
