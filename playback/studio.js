"use strict";
const $=id=>document.getElementById(id);
const names={unassigned:"Provisional · Speaker unconfirmed",empty:"Speech event · No words recognized",
 partial:"Provisional · Partial speaker match · May include other voices",
 conflict:"Provisional · Competing or conflicting voice",uncertain:"Provisional · Needs review",complete:"✓ Turn complete · Speaker match · Identity unverified"};
const prompts={
 first:"First reply · Speak alone for four to six seconds about a fictional appointment without pausing. Then pause.",
 second:"Second reply · Say when you would like to visit in a full sentence. Then pause.",
 confirm:"Pause. Confirm only if both opening replies were yours alone.",
 retry:"Could not establish a clean voice reference. Stop and restart in a quieter space.",
 confirmed:"Please pause while speaker isolation starts.",
 active:"Speaker isolation active. Background voices can match. Check each turn before copying."
};
const failures={
 "insufficient solo evidence":"I couldn’t find enough clear solo speech. Speak one full sentence close to the microphone.",
 "no clean continuous 3 s":"I couldn’t verify three continuous seconds of clear speech. Speak alone for four to six seconds without pausing.",
 "inconsistent opening tiles":"Parts of this reply sounded different to the speaker check. Keep the microphone steady. Try one four-to-six-second sentence alone.",
 "opening conflict":"The two voice samples didn’t match reliably. Please repeat both replies alone."
};
let current=null,count=0;
function buttons(){
 $("start").disabled=!!current;
 $("stop").disabled=!current?.recording;
 $("copy").disabled=!count;
 $("clear").disabled=!!current||!count;
}
const levels=Array(32).fill(0);
function meter(value){
 const ctx=$("meter").getContext("2d");
 levels.shift();levels.push(value);
 ctx.clearRect(0,0,220,56);ctx.fillStyle="#96ead5";
 levels.forEach((v,i)=>{const h=Math.max(3,54*Math.sqrt(v));ctx.fillRect(7*i,28-h/2,4,h)});
}
function release(s){
 s.track?.getTracks().forEach(t=>{t.onended=null;t.stop()});
 s.ctx?.close().catch(()=>{});
 s.track=null;s.ctx=null;
}
function finish(s,message){
 if(s!==current)return;
 current=null;release(s);clearTimeout(s.watch);
 $("state").textContent="Microphone off";document.body.dataset.live="no";
 $("speaker").textContent="Primary speaker · Session ended";
 $("hint").textContent=message+(s.failed?" "+s.failed+" Start again for a fresh setup.":"");
 $("confirm").hidden=$("retry").hidden=true;
 $("draft").dataset.checking="no";levels.fill(0);meter(0);buttons();
}
function accept(s,kind,out){
  const seq=s.seq;
  if(out.session!==s.id || out.sequence!==seq || out.action!==kind ||
      !Number.isSafeInteger(out.samples) || out.samples<s.processed ||
      !(out.stage in prompts))throw Error("sync");
  if(s.confirmed&&!(out.stage==="confirmed"||out.stage==="active"))throw Error("sync");
  if(s.active && (out.stage!=="active"||out.activation!==s.activation))throw Error("sync");
  if(out.stage==="active"){
    if(!s.confirmed||!Number.isSafeInteger(out.activation)||out.activation>out.samples||
       out.route!=="VoxLock")throw Error("sync");
    s.active=true;s.activation=out.activation;
  }
  if(kind==="confirm"){
    if(out.stage!=="confirmed")throw Error("sync");
    s.confirmed=true;
  }else if(out.stage==="confirmed"&&!s.confirmed)throw Error("sync");
  s.processed=out.samples;
  return out;
}
async function request(s,kind,body){
 const headers={"X-Stream-Id":s.id,"X-Sequence":String(s.seq)};
 if(kind==="finish")headers["X-Stop-Reason"]=s.limit?"capture_limit":"operator_stop";
 if(kind==="release")headers["X-Stop-Reason"]=s.reason||"client_error";
 if(kind==="retry")headers["X-Setup-After"]=String(s.retryAt);
 const r=await fetch("/api/"+kind,{method:"POST",headers,
 body,signal:AbortSignal.timeout(60000),keepalive:kind==="release"});
 const out=await r.json();
 if(!r.ok)throw Error(out.failure||kind);
 return kind==="release"?out:accept(s,kind,out);
}
function interrupt(s,message,reason="client_error"){
 if(s!==current)return;
 s.reason=reason;
 request(s,"release").catch(()=>{});
 finish(s,message+" Unfinished speech remains provisional.");
}
function show(out){
 const s=current;
 const setup=["first","second","confirm","retry"].includes(out.stage);
 const failed=out.stage==="retry";
 $("confirm").hidden=out.stage!=="confirm"||!s.recording||s.confirm;
 $("retry").hidden=!failed||!s.recording||s.retry;
 $("retry").textContent=out.retry_reply===2?"Retry second reply":"Restart setup";
 s.failed=failed?"Reply "+out.failed_reply+" was not accepted. "+(failures[out.failure]||"Please try again."):"";
 $("hint").dataset.failed=failed?"yes":"no";
 $("hint").textContent=s.failed||prompts[out.stage];
 if(out.stage==="active"&&out.awaiting_quiet){
   $("hint").textContent="Speech unclear. Pause the background audio and leave a second of quiet. Your voice is still enrolled.";
 }else if(out.stage==="active"&&out.recovered_at!=null&&out.samples-out.recovered_at<48000){
   $("hint").textContent="Ready for your next reply. Your voice is still enrolled.";
 }
 $("caption").dataset.setup=setup?"yes":"no";
 $("captionLabel").textContent=setup?"Enrollment speech · Unverified":"Live · Provisional · May include other voices";
 $("speaker").textContent="Primary speaker · "+({first:"Listening for reply 1 of 2",second:"Listening for reply 2 of 2",
 confirm:"Awaiting confirmation",retry:"Enrollment incomplete",confirmed:"Confirmed",active:"Enrolled"})[out.stage];
 if(setup){
   for(const item of out.cards)if(item.setup&&item.text)s.setupText=item.text;
   $("draft").textContent=out.draft||s.setupText||"";
 }else{
   s.setupText="";
   $("draft").textContent=out.draft;
 }
 $("draft").dataset.checking=out.checking?"yes":"no";
 for(const item of out.cards){
   const row=document.createElement("article"),label=document.createElement("small"),p=document.createElement("p");
   row.className=item.setup?"setup":item.state;
   const ended=item.state==="complete"||item.state==="empty"?"":"Turn ended · ";
   label.textContent=String(++count).padStart(2,"0")+"   "+ended+names[item.state];
   if(item.setup)label.textContent=String(count).padStart(2,"0")+"   Enrollment speech · Unverified"+(item.text?"":" · No words recognized");
   p.dir="auto";p.textContent=item.text;
   row.append(label);
   if(item.state==="complete"||item.state==="partial"||(item.setup&&item.text))row.append(p);
   else if(item.text){
     const review=document.createElement("details"),summary=document.createElement("summary");
     summary.textContent="Review unattributed words";
     review.append(summary,p);row.append(review);
   }
   $("list").prepend(row);
 }
 buttons();
}
async function pump(s){
 if(current!==s||s.busy)return;
 s.busy=true;
 try{
  while(current===s&&(s.blocks.length>=8||s.ended||s.confirm||s.retry)){
    if(s.confirm||s.retry){
      const reply=await request(s,s.retry?"retry":"confirm");
      if(current!==s)return;
      s.confirm=s.retry=false;s.setupText="";show(reply);continue;
    }
    const blocks=s.blocks.splice(0,8),data=new Blob(blocks);
    const out=await request(s,data.size?"audio":"finish",data);
    if(current!==s)return;
    s.seq++;show(out);if(s.confirm||!s.recording)$("confirm").hidden=true;
    if(!data.size){
      finish(s,s.limit?"Three-minute limit reached. A new session needs fresh enrollment.":"Session ended. A new recording requires fresh enrollment.");return;
    }
    $("state").textContent=!s.recording?"Finishing…":s.blocks.length>100?"Listening · Catching up":"Listening";
  }
 }catch(e){
   interrupt(s,e.message==="sync"?"Session out of sync. Stop and enroll again.":
     e.message==="isolation"?"Speaker isolation interrupted. Enroll again.":
     "Local processing interrupted. Please restart.",e.name==="TimeoutError"?"network_timeout":e.message==="sync"?"sync_error":"client_error");
 }
 finally{s.busy=false}
}
function stop(){
 const s=current;if(!s?.recording)return;
 s.recording=false;$("confirm").hidden=$("retry").hidden=true;buttons();$("state").textContent="Finishing…";
 s.node.port.postMessage("stop");
 s.watch=setTimeout(()=>{if(!s.ended)interrupt(s,"Microphone did not finish cleanly.")},4000);
}
$("stop").onclick=stop;
$("retry").onclick=()=>{
 if(!current?.recording||current.retry)return;
 current.retry=true;current.retryAt=current.samples;$("retry").hidden=true;pump(current);
};
$("confirm").onclick=()=>{
 if(!current?.recording||current.confirm)return;
 current.confirm=true;$("confirm").hidden=true;pump(current);
};
$("start").onclick=async()=>{
 if(current)return;
 const s=current={id:crypto.randomUUID(),seq:0,processed:0,blocks:[],samples:0};
 buttons();$("notice").textContent="";$("draft").textContent="";
 $("state").textContent="Starting…";
 try{
   s.ctx=new AudioContext();await s.ctx.resume();
   await s.ctx.audioWorklet.addModule("/mic-worklet.js");
   s.track=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
   if(s!==current)return release(s);
   const res=await request(s,"start");
   if(s!==current)return release(s);
   show(res);s.recording=true;buttons();document.body.dataset.live="yes";
   $("state").textContent="Listening";
   const track=s.track.getAudioTracks()[0];
   track.onended=()=>interrupt(s,"Microphone disconnected.","device_lost");
   s.node=new AudioWorkletNode(s.ctx,"local-microphone",{numberOfOutputs:1,outputChannelCount:[1]});
   s.node.onprocessorerror=()=>interrupt(s,"Audio processing failed.","audio_error");
   s.node.port.onmessage=({data:d})=>{
     if(s!==current)return;
     if((d.end?d.samples:d.offset)!==s.samples)return interrupt(s,"Audio gap detected.","audio_gap");
     if(d.end){s.ended=true;release(s);pump(s);return}
     s.blocks.push(d.pcm);s.samples+=d.pcm.byteLength/2;meter(d.peak);
     if(s.samples>=180*16000){s.limit=true;stop()}
     pump(s);
   };
   s.source=s.ctx.createMediaStreamSource(s.track);s.source.connect(s.node).connect(s.ctx.destination);
 }catch(e){interrupt(s,e.name==="NotAllowedError"?"Microphone permission required.":"Cannot start. Check microphone and local session availability.")}
};
$("copy").onclick=async()=>{
 try{
   const turns=Array.from($("list").querySelectorAll("article.complete")).reverse();
   if(!turns.length){$("notice").textContent="No caller matches to copy. Unattributed words remain available for review.";return}
   await navigator.clipboard.writeText(turns.map(row=>row.innerText).join("\n\n"));
   $("notice").textContent="Copied matches with review labels. Check for other voices before use.";
 }
 catch{$("notice").textContent="Clipboard unavailable. Select the conversation to copy it manually."}
};
$("clear").onclick=()=>{
 if(current)return;
 count=0;$("list").replaceChildren();$("draft").textContent=$("notice").textContent="";buttons();
};
window.addEventListener("pagehide",()=>{if(current)interrupt(current,"Session closed.","page_exit")});
meter(0);buttons();
