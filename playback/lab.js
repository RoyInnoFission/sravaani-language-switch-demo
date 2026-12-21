"use strict";
(() => {
const $ = el;
const paths = [
  "A · Raw SraVaani", "B · SraVaani + Silero",
  "C · Adaptive Smart Turn (recommended)", "D · C + noise filter trial",
  "E · C + conditional speaker checks", "F · Full guarded ASR"
];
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
$("modeStatus").textContent="Local only · Phase 4B";
document.querySelector("h1").textContent="Live ASR lab";
document.querySelector(".intro").textContent="Use fictional details and consenting speakers. All transcripts stay in this lab. No assistant actions.";
const settings=document.querySelector(".live-settings");
const reply=$("micReplyType"), track=$("micLanguageDetection");
settings.innerHTML=`
<fieldset id="labOptions"><label for="architecture">Architecture</label>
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
<p class="labNote">Cosines compare the last completed probe with earlier enrollment anchors. WeSpeaker uses the calibrated embedding space. A dash means no evidence. CPU uses 100% per logical core. Timing excludes assistant response.</p>
</details>`);
const numeric=(x,d=0,unit="")=>Number.isFinite(x)?x.toFixed(d)+unit:"—";
const status=(text,error=false)=>{$("micStatus").textContent=text;$("micStatus").dataset.error=error;};
function preset(){
  const mode=$("architecture").value;
  $("noise").value=mode==="D"?"rumble":"off";
  $("speaker").value=mode==="E"?"conditional":mode==="F"?"strict":"off";
  $("isolate").checked=false;
  track.checked=$("adaptive").checked=$("smart").checked=!"AB".includes(mode);
}
function refresh(){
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
  $("models").textContent="Loaded: SraVaani 1.0 · Silero v6"+
    (inventory.precision?" · precision reread":"")+(inventory.english?" · Whisper Base (English finals)":"")+
    (inventory.smart?" · Smart Turn 3.2":" · Smart Turn unavailable")+
    (inventory.voice?" · ECAPA / WeSpeaker / overlap":" · voice checks on demand")+
    (inventory.loaded?" · VoxLock":inventory.vox?" · VoxLock on demand":" · VoxLock unavailable");
}
async function models(){
  const response=await fetch("/api/models",{cache:"no-store"});
  if(!response.ok) throw Error("Local model inventory unavailable.");
  inventory=await response.json();
}
$("architecture").value="C";
$("architecture").onchange=preset;
$("labOptions").onchange=refresh;
function lock(on){
  $("labOptions").disabled=$("retain").disabled=on;
  $("replay").disabled=$("forget").disabled=on||!saved;
  $("take").textContent=saved?"Take "+saved.id.slice(0,8)+" · "+(saved.samples/rate).toFixed(2)+" s":"No saved take";
  $("micButtonText").textContent=on?"Stop":"Start microphone";
  $("micToggle").disabled=false;
  $("micStage").textContent=on?"Starting":"Ready";
}
$("forget").onclick=()=>{saved=null;lock(false);};
function config(s){
  return {mode:$("architecture").value,context:reply.value,language:track.checked,
    speaker:$("speaker").value,noise:$("noise").value,smart:$("smart").checked,
    adaptive:$("adaptive").checked,isolate:$("isolate").checked,scenario:s.scenario,
    pair:s.pair,replay:s.replay,retain:s.keep,capture:s.capture};
}
async function send(s,path,body){
  const headers={"X-Stream-Id":s.id,"X-Sequence":String(s.seq)};
  if(path==="start")headers["X-Lab-Config"]=JSON.stringify(s.options);
  const response=await fetch("/api/"+path,{method:"POST",headers,body});
  const out=await response.json();
  if(!response.ok)throw Error(out.error||"Local lab request failed.");
  return out;
}
function card(s,t){
  const box=node("article",undefined,"labCard");
  const held=t.held||!t.text;
  box.dataset.held=held;
  const title=held?"Held · provisional":"Final ASR";
  box.append(node("strong",title+" · "+s.options.mode+" · "+t.end.toFixed(2)+" s"),
    node("p",t.text||"No final words"),node("small",[t.reason,t.speaker.status,t.language,
      ...(t.decoders||[])].filter(Boolean).join(" · "),"labNote"));
  const form=node("details",undefined,"labReview labBox");
  const summary=node("summary","Rate this reply");
  const options=node("div",undefined,"labRow");
  for(const [k,label] of Object.entries(tags)){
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
      await send(s,"rate",JSON.stringify({id:t.id,tags,expected:text.value}));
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
  const metrics={"Active ASR":s.options.mode==="A"?"SraVaani · raw":"Silero → SraVaani",
    "Smart Turn · last score":s.options.smart?numeric(d.smart,3)+" · "+d.calls+" calls":"Off",
    "Since VAD speech":numeric(d.silence,0," ms"),"Endpoint":d.endpoint,"Noise filter":d.filter,
    "ECAPA cosine":numeric(v.ecapa,3),"WeSpeaker cosine":numeric(v.wespeaker,3),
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
  for(const t of result.cards)card(s,t);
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
      s.roundTrip=performance.now()-t;s.seq++;paint(s,result);
      if(!n){
        if(s.keep&&!s.replay&&s.samples)saved={id:s.pair,blocks:s.blocks,samples:s.samples,capture:s.capture,scenario:s.scenario};
        current=null;lock(false);$("micLevel").value=0;$("micSpeaking").textContent="Stopped";
        $("micStage").textContent="Finished";status("Save your observations before the next run.");
        $("retain").checked=false;await models();refresh();return;
      }
    }
  }catch(e){cancel(s,e.message);}finally{s.busy=false;}
}
function add(s,data){
  if(s!==current)return;
  s.queue.push(data);s.queued+=data.length;s.samples+=data.length;
  $("micClock").textContent=(s.samples/rate).toFixed(2);
  if(s.queued>rate*30)return cancel(s,"Processing backlog exceeded 30 seconds.");
  if(!s.replay&&s.samples>=rate*180)stop(s);
  pump(s);
}
async function begin(take){
  if(current||dirty.size&&!confirm("Discard unsaved ratings?"))return;
  if(!take&&saved&&$("retain").checked&&!confirm("Replace the previous take on successful capture?"))return;
  dirty.clear();
  const s=current={id:crypto.randomUUID(),pair:take?.id||crypto.randomUUID(),replay:!!take,
    keep:!!take||$("retain").checked,blocks:[],queue:[],queued:0,samples:0,seq:0,
    scenario:take?.scenario??$("scenario").selectedIndex,capture:take?.capture||{}};
  $("scenario").selectedIndex=s.scenario;$("scenario").onchange();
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
    if(take){
      let due=performance.now();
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
