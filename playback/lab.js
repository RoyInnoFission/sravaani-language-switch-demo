"use strict";
(() => {
const $ = el;
const paths = [
  "A · Raw SraVaani", "B · SraVaani + Silero",
  "C · Adaptive Smart Turn (recommended)", "D · C + noise filter trial",
  "E · C + conditional speaker checks", "F · Full guarded ASR"
];
const trials = {A:["dual","on"], B:["ecapa","on"], C:["wespeaker","on"],
  D:["ecapa","conditional"], E:["wespeaker","conditional"], F:["native","on"],XA:["dual","on"],XB:["dual","on"],XC:["dual","on"],XD:["dual","on"],XE:["dual","on"]};
const scenarios = [
  ["Solo", "আজকে ডাক্তার কখন বসবেন?"],
  ["Alternating voices", "১: কাল কি সময় আছে?  ২: বিকেলে হবে?  ১: সকালে চাই।"],
  ["Two overlapping", "একসঙ্গে বলুন — ১: সোমবার সকালে। ২: বিকেলে যাব।"],
  ["Three speakers", "১: নাম লেখাব। ২: আজ নয়। ৩: কাল আসুন।"],
  ["Background first", "পাশ থেকে: ফোনটা দাও। তারপর রোগী: ডাক্তার দেখাতে চাই।"],
  ["Fan", "পাখা চালিয়ে বলুন — রিপোর্ট কখন পাব?"],
  ["Quiet", "আস্তে বলুন — আমার একটু জ্বর আছে।"],
  ["Short replies", "হ্যাঁ।  না।  কাল।  ঠিক আছে।"],
  ["Unfinished thought", "আমি ভাবছিলাম যদি আগামী সপ্তাহে … বুধবার বিকেলে সময় পাওয়া যায় …"],
  ["Hesitation", "আমার … মানে … তিন দিন ধরে কাশি।"],
  ["Doctor and date", "ডাক্তার সেনের কাছে বারোই জুন সকাল দশটায় নাম লেখাব।"],
  ["Interrupt a role-played assistant", "সহকারী: আপনার নাম বলুন …  রোগী: একটু দাঁড়ান, আগে সময়টা বলুন।"]
];
const tags = {correct:"Correct transcription",missing:"Missing patient words",incorrect:"Incorrect words",
  background:"Background speaker included",rejected:"Primary speaker rejected",early:"Premature end",
  late:"Late end",latency:"Excessive latency"};
const rate=16000, packet=2560;
let current=null, saved=null, inventory={}, dirty=new Set();
document.title="SraVaani · Live ASR lab";
$("micView").hidden=false;
$("modeStatus").textContent="Local only · Phase 5B";
document.querySelector("h1").textContent="Live ASR lab";
document.querySelector(".intro").textContent="Use fictional details and consenting speakers. All transcripts stay in this lab. No assistant actions.";
const settings=document.querySelector(".live-settings");
const reply=$("micReplyType"), track=$("micLanguageDetection");
settings.innerHTML=`
<fieldset id="labOptions">
<label for="trial">Experiment</label>
<select id="trial">
<optgroup label="Phase 5B · instrumented">
<option value="XS">S · SraVaani + Silero + Smart Turn</option>
<option value="XR">R · Strict 4B + VoxLock</option>
<option value="XA">A · Dual 5A + VoxLock</option>
<option value="XB">B · VoxLock one thread</option>
<option value="XC">C · Streaming ASR two threads + reuse</option>
<option value="XD">D · Combined</option>
<option value="XE">E · Combined + current audio check</option>
</optgroup>
<option value="">Phase 4B · original controls</option>
<option value="R">Reference · 4B F + VoxLock</option>
<option value="A">5A A · Both + VoxLock</option>
<option value="B">5A B · ECAPA + VoxLock</option>
<option value="C">5A C · WeSpeaker + VoxLock</option>
<option value="D">5A D · ECAPA + conditional VoxLock</option>
<option value="E">5A E · WeSpeaker + conditional VoxLock</option>
<option value="F">5A F · VoxLock native only</option>
</select>
<div id="variants" hidden>
<label for="encoder">Verification encoder</label>
<select id="encoder"><option value="dual">ECAPA + WeSpeaker</option><option value="ecapa">ECAPA only</option>
<option value="wespeaker">WeSpeaker only</option><option value="native">None · extraction only</option></select>
<label for="vox">VoxLock</label><select id="vox"><option value="on">Enabled after enrollment</option>
<option value="conditional">Conditional on earlier risk</option><option value="off">Off</option></select>
<label for="trusted">Confirmed caller-only intervals in seconds</label>
<input id="trusted" placeholder="e.g. 0-6, 8-14" autocomplete="off" spellcheck="false">
<p class="labNote">On replay only, mark known clean intervals from the saved take. Leave blank to observe without enrollment. Two matching turns establish a voice pair. VoxLock needs one continuous 3 s region. Standalone scores are diagnostic only.</p>
</div>
<label for="architecture">Phase 4B base path</label>
<select id="architecture"></select>
<details class="labBox" id="labSettings"><summary>Model controls</summary>
<label for="noise">Environmental noise</label>
<select id="noise"><option value="off">Off · original signal</option><option value="rumble">180 Hz high-pass trial · failed Phase 4A</option></select>
<label for="speaker">Speaker verification</label>
<select id="speaker"><option value="off">Off</option><option value="conditional">Conditional · preserve unverified text</option><option value="strict">Strict · original guard</option></select>
<div class="labRow"><label><input type="checkbox" id="isolate">VoxLock isolation trial</label></div>
<div class="labRow"><label><input type="checkbox" id="smart">Smart Turn v3.2</label>
<label><input type="checkbox" id="adaptive">Adaptive endpoints</label>
<label id="trackLabel">Language tracking</label></div>
<label for="micReplyType">Reply context</label>
<div id="replySlot"></div>
<p class="labNote">Changes apply on the next start or replay. VoxLock needs speaker checks and a confirmed reference. No neural denoiser or telephone echo canceller.</p>
</details>
<label for="scenario">Fictional scenario</label><select id="scenario"></select>
<p id="scenarioText" lang="bn"></p></fieldset>`;
$("replySlot").append(reply);
$("trackLabel").prepend(track);
paths.forEach((v,i)=>$("architecture").add(new Option(v,"ABCDEF"[i])));
scenarios.forEach(([v],i)=>$("scenario").add(new Option(v,i)));
$("scenario").onchange=()=>$("scenarioText").textContent=scenarios[$("scenario").selectedIndex][1];
$("scenario").onchange();
document.querySelector(".live-capture").insertAdjacentHTML("beforeend",`
<p id="plan" class="live-help"></p>
<div class="labRow"><label><input id="retain" type="checkbox">I have consent to keep this take in memory for replay</label></div>
<div class="labRow"><button id="replay" disabled>Replay take</button><button id="forget" disabled>Forget take</button>
<span class="labNote" id="take">No audio saved</span></div>
<p class="labNote" id="models"></p>`);
const facts=$("micClock").closest("dl");
for(const id of ["micPace","micAge","micLoudspeaker"]) $(id).parentElement.remove();
facts.nextElementSibling.remove();
$("micKeptCount").nextElementSibling.textContent="Final";
$("micHeldCount").nextElementSibling.textContent="Held / empty";
$("micTranscriptTitle").textContent="Review replies";
$("micTranscriptTitle").nextElementSibling.textContent="Only saved ratings write text to this computer. Save before changing sessions.";
$("micDraftStatus").textContent="Provisional";
document.querySelector(".live-controls").insertAdjacentHTML("afterend",`
<details id="labDetails" class="panel labBox"><summary>Live diagnostics · models, voice and timing</summary>
<div class="labGrid" id="metrics"></div>
<details id="routing"><summary>5B decoder trace · 16 kHz sample ranges</summary><div id="calls" style="max-height:16rem;overflow:auto"></div></details>
<p class="labNote">Cosines compare the last completed probe with earlier enrollment anchors. 5A shows raw cosines averaged over two anchors. Expand a turn for both scores. A dash means no evidence. CPU uses 100% per logical core. Timing excludes assistant response.</p>
</details>`);
const endpoint=typeof endpointLab==="function"?endpointLab($,()=>saved,()=>!!current):null;
const integrated=typeof preservationLab==="function"?preservationLab($,endpoint,()=>saved):
  typeof integratedLab==="function"?integratedLab($,endpoint,()=>saved):null;
const numeric=(x,d=0,unit="")=>Number.isFinite(x)?x.toFixed(d)+unit:"—";
const status=(text,error=false)=>{$("micStatus").textContent=text;$("micStatus").dataset.error=error;};
function preset(){
  const mode=$("architecture").value;
  $("noise").value=mode==="D"?"rumble":"off";
  $("speaker").value=mode==="E"?"conditional":mode==="F"?"strict":"off";
  $("isolate").checked=false;
  track.checked=$("adaptive").checked=$("smart").checked=!"AB".includes(mode);
}
function chooseTrial(){
  const t=$("trial").value;
  if(trials[t]){
    [$("encoder").value,$("vox").value]=trials[t];
    $("architecture").value="C";
  } else if(t==="R"||t==="XR") $("architecture").value="F";
  else if(t==="XS") $("architecture").value="C";
  preset();
  if(t==="R"||t==="XR")$("isolate").checked=true;
}
function intervals(){
  const raw=$("trusted").value.trim();
  if(!raw)return [];
  return raw.split(",").map(v=>{
    const match=v.match(/^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$/);
    if(!match||+match[1]>=+match[2]||+match[2]>180)throw Error("Use confirmed intervals such as 0-6, 8-14.");
    return [+match[1],+match[2]];
  });
}
function refresh(){
  if(endpoint){
    if(integrated)return integrated.explain();
    endpoint.explain();
    $("plan").textContent="6B · "+$("trial").selectedOptions[0].textContent+" · speaker processing off";
    $("models").textContent="SraVaani 1.0 · Silero v6"+($("trial").value==="6B"?"":" · Smart Turn 3.2");
    return;
  }
  const t=$("trial").value, variant=!!trials[t];
  $("variants").hidden=!variant;
  $("architecture").disabled=!!t;
  $("labSettings").hidden=!!t;
  $("encoder").disabled=t.startsWith("X");
  $("vox").disabled=$("encoder").disabled||$("encoder").value==="native";
  if($("vox").disabled)$("vox").value="on";
  const mode=$("architecture").value, direct="AB".includes(mode);
  for(const c of [track,$("adaptive"),$("speaker")]) c.disabled=direct;
  $("smart").disabled=direct||!$("adaptive").checked||!inventory.smart;
  if($("smart").disabled) $("smart").checked=false;
  reply.disabled=direct||!$("adaptive").checked;
  $("isolate").disabled=!inventory.vox||$("speaker").value==="off";
  if($("isolate").disabled) $("isolate").checked=false;
  $("plan").textContent=[mode==="A"?"Raw · stop to finish":mode==="B"?"Silero · 600 ms":
    !$("adaptive").checked?"Fixed 600 ms":$("smart").checked?"Adaptive + Smart Turn":"Adaptive rules only",
    $("speaker").value+" verification",$("noise").value==="off"?"no filter":"rumble trial",
    $("isolate").checked?"VoxLock requested":"",track.checked?"language tracking":"mixed ASR"].filter(Boolean).join(" · ");
  if(variant){
    const code=Object.keys(trials).find(k=>trials[k].join()==[$("encoder").value,$("vox").value].join());
    $("plan").textContent="5A "+(code||"custom")+" · Adaptive + Smart Turn · "+$("encoder").value+" · VoxLock "+$("vox").value;
  }
  if(t.startsWith("X"))$("plan").textContent="5B · "+$("trial").selectedOptions[0].textContent+" · lab only";
  $("models").textContent="Loaded: SraVaani 1.0 · Silero v6"+
    (inventory.precision?" · precision reread":"")+(inventory.english?" · Whisper Base (English finals)":"")+
    (inventory.smart?" · Smart Turn 3.2":" · Smart Turn unavailable")+
    (inventory.ablation?(inventory.ablation==="native"?" · no verifier":" · "+inventory.ablation+" + pyannote"):inventory.voice?" · ECAPA / WeSpeaker / overlap":" · voice checks on demand")+
    (inventory.extracted||inventory.loaded?" · VoxLock":inventory.vox?" · VoxLock on demand":" · VoxLock unavailable");
}
async function models(){
  const response=await fetch("/api/models",{cache:"no-store"});
  if(!response.ok) throw Error("Local model inventory unavailable.");
  inventory=await response.json();
}
if(!endpoint)$("trial").value="";
$("architecture").value="C";
$("architecture").onchange=preset;
$("trial").onchange=chooseTrial;
$("labOptions").onchange=refresh;
function lock(on){
  $("labOptions").disabled=$("retain").disabled=on;
  $("trusted").disabled=!saved;
  $("replay").disabled=$("forget").disabled=on||!saved;
  $("take").textContent=saved?"Take "+saved.id.slice(0,8)+" · "+(saved.samples/rate).toFixed(2)+" s":"No saved take";
  $("micButtonText").textContent=on?"Stop":"Start microphone";
  $("micToggle").disabled=false;
  $("micStage").textContent=on?"Starting":"Ready";
}
$("forget").onclick=()=>{saved=null;endpoint?.begin(null);$("trusted").value="";lock(false);};
function config(s){
  if(endpoint){
    const arm=integrated?"G":$("trial").value[1],smart=arm!=="B";
    if(smart&&!inventory.smart)throw Error("Smart Turn unavailable.");
    return {...(integrated?integrated.config(s,intervals):{}),endpoint:[arm,s.kind],mode:"C",context:"faq",language:true,speaker:"off",noise:"off",
      smart,adaptive:smart,isolate:false,scenario:s.scenario,pair:s.pair,replay:s.replay,retain:s.keep,capture:s.capture};
  }
  if($("trial").value&&!inventory.smart)throw Error("Smart Turn unavailable for this experiment.");
  const opt={mode:$("architecture").value,context:reply.value,language:track.checked,
    speaker:$("speaker").value,noise:$("noise").value,smart:$("smart").checked,
    adaptive:$("adaptive").checked,isolate:$("isolate").checked,scenario:s.scenario,
    pair:s.pair,replay:s.replay,retain:s.keep,capture:s.capture};
  if(trials[$("trial").value]){
    opt.ablation={encoder:$("encoder").value,isolation:$("vox").value,trusted:s.replay?intervals():[]};
    if(opt.ablation.isolation!=="off"&&!inventory.vox)throw Error("VoxLock unavailable.");
  }
  if($("trial").value.startsWith("X"))opt.realtime=$("trial").value[1];
  if(($("trial").value==="R"||opt.realtime==="R")&&!opt.isolate)throw Error("VoxLock unavailable.");
  return opt;
}
async function send(s,path,body){
  const headers={"X-Stream-Id":s.id,"X-Sequence":String(s.seq)};
  if(path==="start")headers["X-Lab-Config"]=JSON.stringify(s.options)
    .replace(/[^\x20-\x7e]/g,c=>"\\u"+c.charCodeAt(0).toString(16).padStart(4,"0"));
  const response=await fetch("/api/"+path,{method:"POST",headers,body});
  const out=await response.json();
  if(!response.ok)throw Error(out.error||"Local lab request failed.");
  return out;
}
function report(s,t){
  const box=$("turn-"+t.id),v=t.speaker;
  const a=s.options.ablation;
  const title=t.held?"Held · provisional":"Final ASR · lab only";
  box.dataset.held=t.held;
  box.querySelector("strong").textContent=title+" · "+a.encoder+" / "+a.isolation+" · "+t.end.toFixed(2)+" s";
  if(t.id===s.cards.size)$("micEndpointDetail").textContent=v.status;
  const label=box.querySelector(".evidence");
  label.replaceChildren(node("small",v.status+" · coverage "+numeric(v.coverage,1,"%")+" · endpoint "+numeric(t.endpoint_ms,0," ms")+" · speaker wait "+numeric(t.authorization_ms,0," ms"),"labNote"));
  if(v.probes){
    const details=node("details",undefined,"labNote");
    details.append(node("summary","Turn "+t.id+" · "+v.probes.length+" probes · "+t.isolation+" / "+t.activation));
    details.append(node("div","Samples "+v.start+"–"+v.end+" · reference v"+v.version+" · voice "+numeric(v.voiced_ms,0," ms")+
      " · evidence age at endpoint "+numeric(v.decision_age_ms,0," ms")+" · worker "+numeric(v.decision_ms,1," ms")));
    for(const p of v.probes){
      const pair=k=>p.scores?.[k]?.map(x=>x.toFixed(3)).join(" / ")||"—";
      details.append(node("div",p.id+" · "+(p.start/rate).toFixed(2)+"–"+(p.end/rate).toFixed(2)+" s · ECAPA "+pair("ecapa")+
        " · WeSpeaker "+pair("wespeaker")+" · overlap "+numeric(p.overlap_pct,1,"%")+" · "+(p.skip||(!p.clean?"impure":p.match==null?"no anchors":p.match?"match":"conflict"))));
    }
    for(const b of t.checks||[])details.append(node("div","Current audio "+b.start+"–"+b.end+" · "+b.reason));
    label.append(details);
  }
}
function card(s,t){
  const box=node("article",undefined,"labCard");
  const held=t.held||!t.text;
  box.dataset.held=held;
  const title=held?"Held · provisional":"Final ASR";
  box.append(node("strong",title+" · "+(s.options.protected?.[0]||s.options.integrated?.[0]||s.options.endpoint?.[0]||s.options.mode)+" · "+t.end.toFixed(2)+" s"),
    node("p",t.text||"No final words"),node("small",[t.reason,t.speaker.status,t.language,
      ...(t.decoders||[])].filter(Boolean).join(" · "),"labNote"));
  if(s.options.ablation){
    box.id="turn-"+t.id;
    box.querySelector("small").textContent=t.reason+" · "+(t.language||"—");
    box.append(node("div",undefined,"evidence"));
    s.cards.set(t.id,t);
  }
  if(t.waveform){
    const paths=t.waveform.map(r=>r.source+" "+r.start+"–"+r.end).join(", ");
    box.append(node("div",paths+(t.restored?" · matched original reread":"")+" · VAD to card "+numeric(t.clientDelay,0," ms"),"labNote"));
  }
  integrated?.annotate(t,box);
  endpoint?.annotate(t,box);
  const form=node("details",undefined,"labReview labBox");
  const summary=node("summary","Rate this reply");
  const options=node("div",undefined,"labRow");
  for(const [k,label] of Object.entries(endpoint?.tags||tags)){
    const input=node("input");input.type="checkbox";input.value=k;
    const a=node("label");a.append(input,label);options.append(a);
  }
  const text=node("textarea");text.maxLength=2000;text.rows=2;text.placeholder="Optional independent expected transcript";
  text.spellcheck=false;
  const button=node("button","Save rating locally"), note=node("span","","labNote");
  form.oninput=()=>{dirty.add(form);note.textContent=" Unsaved";};
  button.onclick=async()=>{
    const tags=[...options.querySelectorAll(":checked")].map(c=>c.value);
    if(!tags.length&&!text.value.trim()){note.textContent=" Choose an observation or add expected text.";return;}
    button.disabled=true;
    try{
      await send(s,"rate",JSON.stringify({id:t.id,tags,expected:text.value,marks:s.marks,delivery_ms:t.delivery,queue_ms:t.queuedDelay}));
      endpoint?.review(s,t.id,tags);
      dirty.delete(form);summary.textContent="Saved locally · edit rating";form.open=false;
      note.textContent=" Saved";
    }catch(e){note.textContent=" "+e.message;}finally{button.disabled=false;}
  };
  form.append(summary,options,text,button,note);
  box.append(form);$("micTurns").prepend(box);
  $("micEmpty").hidden=true;
  const count=$(held?"micHeldCount":"micKeptCount");
  count.textContent=Number(count.textContent)+1;
  $("micEndpoint").textContent=t.reason+" · "+t.end.toFixed(2)+" s";
  $("micEndpointDetail").textContent=t.speaker.status||title;
  if(t.language)$("micLang").textContent=names[t.language]||t.language;
}
function paint(s,result){
  const d=result.stats,v=d.evidence,a=v.caller_activity||{};
  $("micDraft").hidden=!result.draft;
  $("micCaption").textContent=result.draft;
  if(d.language)$("micLang").textContent=names[d.language]||d.language;
  $("micSpeaking").textContent=s.options.mode==="A"?"VAD off":d.silence==null?"No speech yet":d.silence<160?"Speech":"Pause";
  $("micVoiceStatus").textContent=d.reference;
  $("micIsolation").textContent=d.isolation;
  const last=v.probes?.at(-1)?.scores;
  const cosine=k=>numeric(last?.[k]?last[k].reduce((n,x)=>n+x,0)/last[k].length:v[k],3);
  const metrics={"Active ASR":s.options.mode==="A"?"SraVaani · raw":"Silero → SraVaani",
    "Smart Turn · last score":s.options.smart?numeric(d.smart,3)+" · "+d.calls+" calls":"Off",
    "Since VAD speech":numeric(d.silence,0," ms"),"Endpoint":d.endpoint,"Noise filter":d.filter,
    "ECAPA cosine":cosine("ecapa"),"WeSpeaker cosine":cosine("wespeaker"),
    "Speaker probe":d.probe,"Last voice decision":v.status,"Other voice":numeric(a.other_ms,0," ms"),
    "Overlap":numeric(v.overlap_pct,1,"%"),"VoxLock":d.isolation,
    "Packet processing":numeric(d.ms,1," ms"),"Round trip":numeric(s.roundTrip,1," ms"),
    "Audio backlog":numeric(s.queued/16,0," ms"),"Active RTF":numeric(d.rtf,3),
    "Process CPU":numeric(d.cpu,1,"%"),"RAM":numeric(d.ram,1," MiB"),
    "Browser audio settings":JSON.stringify(s.capture)};
  $("metrics").replaceChildren();
  for(const [k,value] of Object.entries(metrics)){
    const div=node("div");div.append(node("small",k),node("b",value??"—"));$("metrics").append(div);
  }
  if(d.profile){
    for(const [label,value] of Object.entries({
      "Encoder used":d.encoder==="native"?"None":d.encoder,"VoxLock starts":d.activations+" · "+d.activation,
      "Reference turns (sample IDs)":d.enrolled.join(", ")||"—","Last turn evidence":v.status||"—",
      "Last turn coverage":numeric(v.coverage,1,"%"),"Standalone calibration":["ecapa","wespeaker"].includes(d.encoder)?(d.available?"diagnostic":"missing · scores only"):"—",
      "Opening recheck · review only":d.retro.map(r=>r.turn+" "+r.review).join(", ")||"—"
    })){
      const div=node("div");div.append(node("small",label),node("b",value));$("metrics").append(div);
    }
    for(const [model,[calls,wall,cpu]] of Object.entries(d.profile)){
      const div=node("div");div.append(node("small",model+" · "+calls+" calls"),
        node("b",wall+" ms wall / "+cpu+" ms thread CPU"));$("metrics").append(div);
    }
  }
  if(integrated)integrated.update(s,result);
  if(endpoint)endpoint.update(s,result);
  if(d.trial)diagnostics(s,result);
  for(const t of result.cards)card(s,t);
  if(s.options.ablation){
    for(const t of result.cards)report(s,t);
    for(const change of result.updates){
      const t=s.cards.get(change.id);
      if(t)report(s,Object.assign(t,change));
    }
    const held=[...s.cards.values()].filter(c=>c.held).length;
    $("micHeldCount").textContent=held;
    $("micKeptCount").textContent=s.cards.size-held;
  }
}
function diagnostics(s,result){
  const d=result.stats,c=d.voxCounts,now=performance.now();
  const value=(label,v)=>{
    const div=node("div");div.append(node("small",label),node("b",v));$("metrics").append(div);
  };
  for(const t of result.cards){
    if(t.last!=null){
      t.clientDelay=now-s.origin-1000*t.last;
      if(t.text)s.finalTimes.push(t.clientDelay);
    }
  }
  for(const u of result.updates||[])s.waits.push(u.authorization_ms);
  if(result.draft&&result.draft!==s.previous){
    s.partials.push(now-s.origin-(s.sent-d.buffered)/16);
    if(result.draftStart!=null&&s.firstTurn!==result.draftTurn){
      s.firstTurn=result.draftTurn;s.onsets.push(now-s.origin-result.draftStart/16);
    }
  }
  s.previous=result.draft;
  const depth=s.queued/16;
  s.depths.push(depth);
  s.run=depth>160?s.run+s.size/16:0;
  s.longest=Math.max(s.longest,s.run);
  const distribution=xs=>{
    if(!xs.length)return "—";
    const v=[...xs].sort((x,y)=>x-y);
    return [.5,.95,.99].map(q=>Math.round(v[Math.ceil(q*v.length)-1])).join(" / ")+" ms";
  };
  value("Input · mono 16 kHz","20 ms capture · "+(s.replay?"replay":"live")+" · "+s.samples+" samples");
  value("Capture clock drift",numeric(s.drift,1," ms"));
  value("5B lab only","No assistant actions");
  value("Queue depth · last 12 packets (ms)",s.depths.slice(-12).map(Math.round).join(" · "));
  value("Maximum queue / sustained >160 ms",Math.round(Math.max(...s.depths))+" / "+Math.round(s.longest)+" ms");
  value("Oldest unsent audio",depth?numeric(now-s.origin-s.sent/16,0," ms"):"—");
  value("Transport + serialization",numeric(Math.max(0,s.roundTrip-d.ms),1," ms"));
  value("Sustained RTF · includes pacing",numeric((now-s.origin)/Math.max(1,s.sent/16),3));
  for(const [k,xs] of [["Packet",s.times],["Routed audio edge to draft",s.partials],["VAD onset to first draft",s.onsets],["VAD to text",s.finalTimes],["Speaker wait",s.waits]])
    value(k+" · p50 / 95 / 99",distribution(xs));
  for(const [label,key] of [["Push","push"],["Neural runs","neural"],["Buffer only","buffer"],["Flush","flush"],
      ["Streams","streams"],["Zero packets","digital_silence"]])value("VoxLock · "+label,String(c[key]||0));
  value("Routing · pending samples",d.activation+" · "+d.buffered);
  value("Exact span hits / reused",(c.duplicate||0)+" / "+(c.reused||0));
  for(const [k,[n,w,cpu]] of Object.entries(d.timings)){
    if(!d.profile||!d.profile[k])value(k+" · "+n+" calls",w+" ms wall / "+cpu+" ms thread CPU");
  }
  for(const event of result.decodes){
    const ranges=event.ranges.map(r=>r.source+" "+r.start+"–"+r.end).join(", ");
    $("calls").prepend(node("div","T"+event.turn+" · "+event.kind+" · "+ranges+" · "+event.samples+
      " samples · "+event.active+" · "+event.ms+" ms "+(event.fallback||"")+(event.cache?" reused":"")+(event.error?" failed":""),"labNote"));
  }
}
function free(s){
  clearTimeout(s.timer);s.media?.getTracks().forEach(t=>t.stop());
  if(s.ctx&&s.ctx.state!=="closed")s.ctx.close().catch(()=>{});
}
function cancel(s,error){
  if(s!==current)return;
  current=null;free(s);send(s,"release").catch(()=>{});lock(false);
  status(error,true);
}
function stop(s){
  if(s.stopping)return;
  if(!s.node||s.replay)return cancel(s,"Session cancelled.");
  s.stopping=true;$("micToggle").disabled=true;status("Draining captured audio…");
  s.node.port.postMessage("stop");
  s.timer=setTimeout(()=>cancel(s,"Capture did not confirm the last samples."),5000);
}
async function pump(s){
  if(s.busy||s!==current)return;
  s.busy=true;
  try{
    while(current===s&&(s.queued>=packet||s.ended)){
      const n=Math.min(s.queued,packet);
      const data=new Int16Array(n);
      let offset=0;
      while(offset<n){
        const block=s.queue.shift();
        const take=Math.min(n-offset,block.length);
        data.set(block.subarray(0,take),offset);
        if(take<block.length)s.queue.unshift(block.subarray(take));
        offset+=take;
      }
      s.queued-=n;
      if(n&&s.keep&&!s.replay)s.blocks.push(data);
      const t=performance.now();
      const result=await send(s,n?"audio":"finish",n?data.buffer:undefined);
      if(s!==current)return;
      s.roundTrip=performance.now()-t;s.seq++;s.sent+=n;s.size=n;s.times.push(s.roundTrip);paint(s,result);
      if(!n){
        if(s.keep&&!s.replay&&s.samples)$("trusted").value="";
        if(s.keep&&!s.replay&&s.samples)saved={id:s.pair,blocks:s.blocks,samples:s.samples,capture:s.capture,scenario:s.scenario,marks:s.marks,kind:s.kind};
        current=null;lock(false);endpoint?.draw();$("micLevel").value=0;$("micSpeaking").textContent="Stopped";
        $("micStage").textContent="Finished";status("Save your observations before the next run.");
        $("retain").checked=false;await models();refresh();return;
      }
    }
  }catch(e){cancel(s,e.message);}finally{s.busy=false;}
}
function add(s,data){
  if(s!==current)return;
  s.queue.push(data);s.queued+=data.length;s.samples+=data.length;
  s.drift=performance.now()-s.origin-s.samples/16;
  $("micClock").textContent=(s.samples/rate).toFixed(2);
  if(integrated&&s.queued>rate*30)status("Processing is behind. All queued audio will drain before review.");
  else if(s.queued>rate*30)return cancel(s,"Processing backlog exceeded 30 seconds.");
  if(!s.replay&&s.samples>=rate*180)stop(s);
  pump(s);
}
async function begin(take){
  if(current||dirty.size&&!confirm("Discard unsaved ratings?"))return;
  if(!take&&saved&&$("retain").checked&&!confirm("Replace the previous take on successful capture?"))return;
  dirty.clear();
  $("calls").replaceChildren();
  const s=current={sent:0,run:0,longest:0,depths:[],onsets:[],times:[],partials:[],finalTimes:[],waits:[],cards:new Map(),id:crypto.randomUUID(),pair:take?.id||crypto.randomUUID(),replay:!!take,
    keep:!!take||$("retain").checked,blocks:[],queue:[],queued:0,samples:0,seq:0,
    scenario:take?.scenario??$("scenario").selectedIndex,capture:take?.capture||{}};
  if(!endpoint||$("scenario").selectedIndex!==s.scenario){
    $("scenario").selectedIndex=s.scenario;$("scenario").onchange();
    if(endpoint&&take?.kind)$("expected").value=take.kind;
  }
  endpoint?.begin(s,take);
  lock(true);status("Preparing local session…");
  $("micTurns").replaceChildren();$("metrics").replaceChildren();
  $("micKeptCount").textContent=$("micHeldCount").textContent="0";
  for(const id of ["micLang","micEndpoint","micEndpointDetail","micVoiceStatus","micIsolation","micSpeaking"])$(id).textContent="—";
  $("micDraft").hidden=true;$("micEmpty").hidden=false;
  try{
    if(!take){
      s.ctx=new AudioContext();await s.ctx.resume();
      await s.ctx.audioWorklet.addModule("/mic-worklet.js");
      if(current!==s)return;
      s.media=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,noiseSuppression:false,echoCancellation:false,autoGainControl:false}});
      if(current!==s)return free(s);
      const track=s.media.getAudioTracks()[0],settings=track.getSettings();
      for(const k of ["noiseSuppression","echoCancellation","autoGainControl","sampleRate"])
        if(settings[k]!==undefined)s.capture[k]=settings[k];
      track.onended=()=>{if(current===s)stop(s);};
    }
    s.options=config(s);await send(s,"start");
    if(s!==current)return send(s,"release");
    await models();refresh();
    if(s!==current)return;
    $("micStage").textContent=take?"Replaying":"Listening";
    status(take?"Replaying the same PCM in real time.":"Speak naturally. Stop to finish. Maximum 3 minutes.");
    s.origin=performance.now();
    if(take){
      let due=s.origin;
      for(const block of take.blocks){
        due+=block.length/16;
        await new Promise(resolve=>setTimeout(resolve,Math.max(0,due-performance.now())));
        if(current!==s)return;
        add(s,block);
      }
      s.ended=true;pump(s);return;
    }
    s.node=new AudioWorkletNode(s.ctx,"local-microphone",{numberOfOutputs:1,outputChannelCount:[1]});
    s.node.port.onmessage=({data})=>{
      if(s!==current||s.ended)return;
      if((data.end?data.samples:data.offset)!==s.samples)return cancel(s,"Capture clock discontinuity.");
      if(data.end){s.ended=true;free(s);pump(s);return;}
      $("micLevel").value=Math.min(1,data.peak*3);add(s,new Int16Array(data.pcm));
    };
    s.node.onprocessorerror=()=>cancel(s,"Microphone processing failed.");
    s.source=s.ctx.createMediaStreamSource(s.media);s.source.connect(s.node).connect(s.ctx.destination);
  }catch(e){cancel(s,e.message);}
}
$("micToggle").onclick=()=>current?stop(current):begin(null);
$("replay").onclick=()=>begin(saved);
window.addEventListener("pagehide",()=>{if(current)cancel(current,"Closed");saved=null;});
$("micToggle").disabled=true;
models().then(()=>{preset();refresh();lock(false);}).catch(e=>status(e.message,true));
})();
