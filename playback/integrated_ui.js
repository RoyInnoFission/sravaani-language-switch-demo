// Only included by the loopback --integrated launcher. PCM stays in this take.
function integratedLab($,endpoint,getSaved){
  const labels=["Raw G baseline","Raw G + dual checks","Raw G timing + extracted reread",
    "Extracted G + dual checks","Attributed G + dual checks"];
  document.title="Speaker and endpoint lab · 7A";
  document.querySelector("h1").textContent="Speaker and endpoint lab";
  $("modeStatus").textContent="Phase 7A · Review only";
  $("trial").replaceChildren(...labels.map((v,i)=>new Option("H"+i+" · "+v,"H"+i)));
  Object.assign(endpoint.tags,{caller:"Correct caller transcription",background:"Background speaker included",
    rejected:"Incorrect caller rejection",background_late:"Background-induced late endpoint"});
  endpoint.tags.missing="Missing caller words";
  $("labDetails").hidden=false;
  $("routing").hidden=true;
  const field=$("trusted");
  const label=document.querySelector('label[for="trusted"]');
  $("expected").after(label,field);
  field.insertAdjacentHTML("afterend",`
    <p id="referenceHelp" class="labNote">For fictional takes only. On replay, enter two confirmed solo replies in chronological order.
    Include one continuous stretch of speech longer than 3 seconds. End each interval during the following pause.
    Leave blank to study uncertain enrollment. Never mark mixed speech as clean.</p>`);
  $("epCanvas").insertAdjacentHTML("beforebegin",`
    <section id="integratedPanel">
      <p id="source7" class="labNote"></p>
      <canvas id="waves7" style="width:100%;height:154px;display:block" aria-label="Original and extracted waveform and activity"></canvas>
      <label for="listen7">Playback from timeline cursor</label>
      <select id="listen7"><option>Original microphone</option><option disabled>VoxLock output after activation</option></select>
      <p class="labNote">The colored bands show Silero activity. Extracted speech is a target estimate and can include another voice.
      Red underlines show H4 vetoes. The timeline below shows the actual endpoint input. All words are held for review.</p>
    </section>`);
  const listen=$("listen7"),canvas=$("waves7");
  listen.onchange=endpoint.stop;
  function reset(){
    listen.selectedIndex=0;
    listen.options[1].disabled=true;
    $("source7").textContent="Record a fictional take or replay with confirmed caller intervals.";
    canvas.width=canvas.width;
  }
  $("integratedPanel").addEventListener("resetTake",reset);
  reset();
  function explain(){
    if($("preserveMode"))return;
    const arm=$("trial").value;
    $("plan").textContent="7A · "+$("trial").selectedOptions[0].textContent+" · Held for review";
    $("models").textContent="SraVaani · Silero · Smart Turn · G"+(arm==="H0"?"":" · ECAPA + WeSpeaker + Pyannote")+
      (["H2","H3","H4"].includes(arm)?" · VoxLock after confirmed speech":"");
    $("epPolicy").hidden=false;
    $("epPolicy").textContent="G · "+$("expected").selectedOptions[0].textContent+
      " · "+(arm==="H0"?"Raw control without verification.":"Recurring voices have no assigned role until independently confirmed.");
  }
  $("scenario").addEventListener("change",explain);
  $("expected").addEventListener("change",explain);
  $("nextGuide").addEventListener("click",explain);
  function config(s,parse){
    const arm=$("trial").value;
    const refs=s.replay&&arm!=="H0"?parse():[];
    if(refs.some(([a,b],i)=>Math.round(b*16000)>getSaved().samples||(i&&a<refs[i-1][1])))
      throw Error("Use disjoint, chronological intervals within the retained take.");
    return {integrated:[arm,refs]};
  }
  function unpack(encoded){
    return new Int16Array(Uint8Array.from(atob(encoded),c=>c.charCodeAt(0)).buffer);
  }
  function plot(s,at,n){
    if(!n)return;
    const w=canvas.clientWidth,r=window.devicePixelRatio||1;
    if(!w)return;
    canvas.width=w*r;canvas.height=154*r;
    const c=canvas.getContext("2d");c.scale(r,r);
    function lane(y,title,color,peaks,vad){
      c.fillStyle="#f0f5f4";c.fillRect(0,y+18,w,51);
      c.fillStyle=color;c.font="12px system-ui";c.fillText(title,4,y+13);
      c.globalAlpha=.19;
      for(const [a,b] of vad)c.fillRect(w*a/n,y+18,w*(b-a)/n,51);
      c.globalAlpha=1;
      const scale=w*160/n;
      for(const [pos,peak] of peaks){
        const h=23*Math.min(1,Math.sqrt(peak/32768));
        c.fillRect(pos*w/n,y+44-h,Math.max(1,scale),2*h);
      }
    }
    lane(0,"Raw · any speech","#126953",s.rawPeaks,s.anyVoice);
    lane(77,s.activation==null?"VoxLock · inactive":"VoxLock · target estimate from "+(s.activation/16000).toFixed(2)+" s",
      "#3b57ad",s.extPeaks,s.targetVoice);
    c.fillStyle="#b43219";
    for(const pos of s.vetoes)c.fillRect(pos*w/n,146,w*20480/n,4);
    c.fillStyle="#28333a";c.fillRect(Math.min(w-1,w*at/n),0,1,154);
  }
  function peaks(x,offset,array){
    for(let i=0;i<x.length;i+=160){
      let peak=0;
      for(let j=i;j<Math.min(i+160,x.length);j++)peak=Math.max(peak,Math.abs(x[j]));
      array.push([offset+i,peak]);
    }
  }
  function update(s,result){
    const i=result.integrated;
    if(!s.plot){
      Object.assign(s,{rawPeaks:[],extPeaks:[],anyVoice:[],targetVoice:[],rawPosition:0,vetoes:new Set()});
      s.plot=(at,n)=>plot(s,at,n);
      s.listenExtracted=()=>listen.selectedIndex===1&&s.activation!=null;
    }
    s.activation=i.activation;
    if(i.peaks){
      i.peaks.forEach((peak,j)=>s.rawPeaks.push([i.input_start+160*j,peak]));
      i.ext_peaks.forEach((peak,j)=>s.extPeaks.push([i.start+160*j,peak]));
    }
    if(i.wave){
      const raw=unpack(i.wave);
      peaks(raw,s.rawPosition,s.rawPeaks);s.rawPosition+=raw.length;
    }
    if(i.isolated){
      const x=unpack(i.isolated);
      if(!s.isolated)s.isolated=new Int16Array(getSaved()?.samples||181*16000);
      s.isolated.set(x,i.start);peaks(x,i.start,s.extPeaks);
      listen.options[1].disabled=false;
    }
    if(i.end>i.start){
      const left=Math.max(0,i.end-32000);
      const revise=(prior,newer)=>prior.map(([a,b])=>[a,Math.min(b,left)]).filter(([a,b])=>a<b).concat(newer);
      s.anyVoice=revise(s.anyVoice,i.raw);
      s.targetVoice=revise(s.targetVoice,i.target);
    }
    if(i.gate?.reason==="nonmatch veto")s.vetoes.add(i.gate.start);
    $("source7").textContent=[i.arm,"Caller "+i.reference,i.remaining?i.remaining+" pending intervals":"","VoxLock "+i.extraction,
      "Endpoint "+i.path,"Recognition "+(i.arm==="H2"&&i.activation!=null?"extracted reread":i.path),
      Math.round(i.pending/16)+" ms buffered",i.gate?.reason,s.vetoes.size?("Vetoed blocks "+s.vetoes.size):"",
      !s.keep?"Enable retention for listening":""].filter(Boolean).join(" · ");
  }
  function annotate(t,box){
    const v=t.speaker;
    box.append(node("strong","Held · "+t.authorization),
      node("p","Recognition "+t.recognition+" · endpoint "+t.endpoint_source+
        " · samples "+t.sample_start+"–"+t.sample_end,"labNote"));
    const scores=k=>k?.map(x=>x.toFixed(3)).join(" / ")||"—";
    for(const p of v.probes||[]){
      box.append(node("div",p.start+"–"+p.end+" · ECAPA "+scores(p.scores?.ecapa)+
        " · WeSpeaker "+scores(p.scores?.wespeaker)+" · fusion "+(p.scores?.trained?.toFixed(3)??"—")+
        " · overlap "+(p.overlap_pct==null?"—":p.overlap_pct+"%")+" · "+
        (p.skip||(!p.clean?"uncertain":p.match==null?"unscored":p.match?"match":"nonmatch")),"labNote"));
    }
  }
  return {explain,config,update,annotate};
}
