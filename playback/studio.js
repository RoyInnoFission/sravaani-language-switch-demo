"use strict";
const $=id=>document.getElementById(id);
const names={unassigned:"Provisional · Speaker unconfirmed",empty:"Speech event · No words recognized",
 conflict:"Provisional · Competing or conflicting voice",uncertain:"Provisional · Needs review",complete:"✓ Turn complete · Likely caller · Purity unverified"};
const prompts={
 first:"First reply · Speak alone for at least four continuous seconds about a fictional appointment. Then pause.",
 second:"Second reply · Say when you would like to visit in a full sentence. Then pause.",
 confirm:"Pause. Confirm only if both opening replies were yours alone.",
 retry:"Could not establish a clean voice reference. Stop and restart in a quieter space.",
 confirmed:"Please pause while speaker isolation starts.",
 active:"Speaker isolation active. Speaker matches can be wrong. Review each turn."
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
 $("hint").textContent=message;$("confirm").hidden=true;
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
 const r=await fetch("/api/"+kind,{method:"POST",headers:{"X-Stream-Id":s.id,"X-Sequence":String(s.seq)},
 body,signal:AbortSignal.timeout(60000),keepalive:kind==="release"});
 const out=await r.json();
 if(!r.ok)throw Error(out.failure||kind);
 return kind==="release"?out:accept(s,kind,out);
}
function interrupt(s,message){
 if(s!==current)return;
 request(s,"release").catch(()=>{});
 finish(s,message+" Unfinished speech remains provisional.");
}
function show(out){
 $("confirm").hidden=out.stage!=="confirm";
 $("hint").textContent=prompts[out.stage];
 $("speaker").textContent="Primary speaker · "+({first:"Listening for reply 1 of 2",second:"Listening for reply 2 of 2",
 confirm:"Awaiting confirmation",retry:"Enrollment incomplete",confirmed:"Confirmed",active:"Enrolled"})[out.stage];
 $("draft").textContent=out.draft;
 $("draft").dataset.checking=out.checking?"yes":"no";
 for(const item of out.cards){
   const row=document.createElement("article"),label=document.createElement("small"),p=document.createElement("p");
   row.className=item.state;
   const ended=item.state==="complete"||item.state==="empty"?"":"Turn ended · ";
   label.textContent=String(++count).padStart(2,"0")+"   "+ended+names[item.state];
   p.dir="auto";p.textContent=item.text;
   row.append(label);
   if(item.state==="complete")row.append(p);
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
  while(current===s&&(s.blocks.length>=8||s.ended||s.confirm)){
    if(s.confirm){
      const reply=await request(s,"confirm");
      if(current!==s)return;
      s.confirm=false;show(reply);continue;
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
     "Local processing interrupted. Please restart.");
 }
 finally{s.busy=false}
}
function stop(){
 const s=current;if(!s?.recording)return;
 s.recording=false;$("confirm").hidden=true;buttons();$("state").textContent="Finishing…";
 s.node.port.postMessage("stop");
 s.watch=setTimeout(()=>{if(!s.ended)interrupt(s,"Microphone did not finish cleanly.")},4000);
}
$("stop").onclick=stop;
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
   track.onended=()=>interrupt(s,"Microphone disconnected.");
   s.node=new AudioWorkletNode(s.ctx,"local-microphone",{numberOfOutputs:1,outputChannelCount:[1]});
   s.node.onprocessorerror=()=>interrupt(s,"Audio processing failed.");
   s.node.port.onmessage=({data:d})=>{
     if(s!==current)return;
     if((d.end?d.samples:d.offset)!==s.samples)return interrupt(s,"Audio gap detected.");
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
   $("notice").textContent="Copied likely caller turns with review labels. Unattributed words excluded.";
 }
 catch{$("notice").textContent="Clipboard unavailable. Select the conversation to copy it manually."}
};
$("clear").onclick=()=>{
 if(current)return;
 count=0;$("list").replaceChildren();$("draft").textContent=$("notice").textContent="";buttons();
};
window.addEventListener("pagehide",()=>{if(current)interrupt(current,"Session closed.")});
meter(0);buttons();
