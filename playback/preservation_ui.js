// Opt-in 7B lab. The assistant question is simulated and never drives an action.
function preservationLab($,endpoint,saved){
  const base=integratedLab($,endpoint,saved);
  const labels=["H3 reference","Residual leakage review","Caller endpoint protection",
    "Automatic opening","Confirmed reference + review"];
  document.title="Caller preservation · 7B";
  document.querySelector("h1").textContent="Caller preservation lab";
  $("modeStatus").textContent="Phase 7B · Held for review";
  $("trial").replaceChildren(...labels.map((v,i)=>new Option("I"+i+" · "+v,"I"+i)));
  const expected=$("expected");
  const label=id=>document.querySelector('label[for="'+id+'"]');
  $("trial").insertAdjacentHTML("afterend",`
    <p class="labNote" id="start7b">Start with I0. Retain a fictional take. Listen and mark two clean caller intervals,
    then replay I0 and I1 on the same audio.</p>
    <div id="opening7b" hidden>
      <label for="enroll7b">Opening exchange</label>
      <select id="enroll7b"><option value="observe">Observe without role information</option>
      <option value="guided">Simulate two prompted answers</option>
      <option value="confirmed">Confirmed intervals on replay</option></select>
      <p class="labNote">For a guided opening, answer two fictional questions in separate turns.
      Speak alone for at least four continuous seconds, pause, then give a second natural answer.
      A recurring voice is not proof of caller identity.</p>
    </div>`);
  label("expected").insertAdjacentHTML("beforebegin",`
    <label for="preserveMode">Reply context</label>
    <select id="preserveMode"><option value="manual">Manual comparison</option>
      <option value="auto">Automatic from prior question or state</option>
      <option value="unknown">Unknown · open reply</option></select>
    <div id="dialogue7b" hidden>
      <label for="preceding7b">Previous assistant question · fictional only</label>
      <input id="preceding7b" maxlength="300" autocomplete="off" placeholder="কোন তারিখে আসবেন?">
      <label for="slot7b">Dialogue state</label><select id="slot7b">
        <option value="">Infer from question</option></select>
    </div>`);
  for(const opt of expected.options)$("slot7b").add(new Option(opt.text,opt.value));
  $("source7").insertAdjacentHTML("afterend",`
    <div id="progress7b" class="labNote" style="padding:12px;background:#edf6f3;border-radius:10px"></div>`);
  $("listen7").nextElementSibling.textContent="Activity bands show any speech and estimated target speech. The timeline below shows G decisions. Every transcript stays in review.";
  if(window.unified){
    document.title="SraVaani · Engineering";
    document.querySelector("h1").textContent="SraVaani engineering lab";
    $("modeStatus").textContent="Reference comparison · Held for review";
    $("trial").add(new Option("I0 · Exact reuse candidate","reuse"),1);
    $("trial").insertAdjacentHTML("beforebegin",'<label><input type="checkbox" id="advancedArms"> Advanced experiments</label>');
    $("labDetails").insertAdjacentHTML("beforeend",`<details><summary>Last office session · sample trace</summary>
      <button type="button" id="readOffice">Refresh local trace</button>
      <pre style="white-space:pre-wrap;overflow:auto;max-height:22rem" id="officeTrace"></pre></details>`);
    $("readOffice").onclick=async()=>{
      try{
        const r=await fetch("/api/office-trace",{headers:{"X-Local-Review":"1"},cache:"no-store"});
        if(!r.ok)throw Error();
        const rows=await r.json();
        $("officeTrace").textContent=rows.filter((x,j)=>!j||j===rows.length-1||x.cards.length||
          x.memory_reset!==rows[j-1].memory_reset||x.stage!==rows[j-1].stage||x.path!==rows[j-1].path||x.starts!==rows[j-1].starts)
          .map(x=>JSON.stringify(x)).join("\n")||"No office packets yet.";
      }catch{$("officeTrace").textContent="Office trace unavailable."}
    };
    $("advancedArms").onchange=()=>{
      for(const opt of $("trial").options)opt.hidden=!$("advancedArms").checked&&["I1","I2","I4"].includes(opt.value);
      if($("trial").selectedOptions[0].hidden)$("trial").value="I0";
      explain();
    };
    $("advancedArms").onchange();
    $("start7b").textContent="Start with I0. Retain a fictional take with two clean replies. Confirm the intervals and replay I0, then the reuse candidate. Choose I3 for guided enrollment.";
    $("integratedPanel").insertAdjacentHTML("beforeend",'<details><summary>Model timings after stop</summary><p id="timings" class="labNote"></p></details>');
  }
  function explain(){
    const arm=$("trial").value,auto=arm==="I3",mode=$("preserveMode").value;
    $("opening7b").hidden=!auto;
    for(const elem of [$("trusted"),label("trusted"),$("referenceHelp")]){
      elem.hidden=auto&&$("enroll7b").value!=="confirmed";
    }
    $("dialogue7b").hidden=mode!=="auto";
    expected.hidden=label("expected").hidden=mode!=="manual";
    $("plan").textContent=(window.unified?"":"7B · ")+$("trial").selectedOptions[0].textContent+" · No delivery";
    $("models").textContent="SraVaani · Silero · Smart Turn · G · VoxLock · ECAPA · WeSpeaker · Pyannote";
    $("epPolicy").hidden=false;
    $("epPolicy").textContent="G · "+(mode==="manual"?expected.selectedOptions[0].textContent:
      mode==="auto"?"Dialogue state takes priority. Ambiguous questions use open reply.":"Open reply");
  }
  $("integratedPanel").addEventListener("resetTake",()=>{
    $("progress7b").textContent="Waiting for speech. No speaker selected.";
    explain();
  });
  $("nextGuide").addEventListener("click",explain);
  $("scenario").addEventListener("change",explain);
  function config(s,parse){
    const arm=$("trial").value,mode=$("preserveMode").value;
    const role=arm==="I3"?$("enroll7b").value:"confirmed";
    const refs=role==="confirmed"?base.config(s,parse).integrated[1]:[];
    return {integrated:["H3",refs],reuse:arm==="reuse",protected:[arm==="reuse"?"I0":arm,mode,
      mode==="auto"?$("preceding7b").value:"",mode==="auto"?$("slot7b").value:"",role==="guided"]};
  }
  function update(s,out){
    base.update(s,out);
    const i=out.integrated;
    if($("timings"))$("timings").textContent=Object.entries(i.timings||{}).map(([k,v])=>k+" · "+v[0]+" calls / "+Math.round(v[1])+" ms").join(" | ");
    if(s.options.reuse)$("source7").textContent+=" · Exact reuse";
    s.kind=i.context;
    const kind=Array.from(expected.options).find(o=>o.value===i.context)?.text;
    $("progress7b").textContent=[kind+" ("+i.origin+")",i.opening,i.anchor_count+"/2 anchors",
      i.sample?"3 s sample ready":"No reference waveform",i.eligible+"/"+i.tiles+" eligible tiles",
      i.trims+" protected tails",...Object.entries(i.flags).map(([k,v])=>v+" × "+k)].join(" · ");
  }
  function annotate(t,box){
    const r=t.residual;
    if(r){
      const flag=node("p",r.status);
      flag.style.cssText="font-weight:650;padding:10px;border-radius:8px;background:"+
        (r.status.startsWith("quarantine")?"#ffe2cd":"#edf6f3");
      box.append(flag);
      const agree=b=>b==null?"—":b?"same":"different";
      box.append(node("div",["Recognition path voice "+Math.round(r.voiced_ms)+" ms",
        "gain "+r.gain+" dB","CTC margin "+(r.margin??"—"),"draft vs final "+agree(r.agreement),
        "extracted conflict "+(r.extracted_conflict==null?"—":r.extracted_conflict?"supported":"unconfirmed"),
        "fresh decode "+agree(r.reset_agreement),"protected tails "+r.trims.length].join(" · "),"labNote"));
    }
    if(r?.activity.length)box.append(node("div","Speech samples "+r.activity.map(([a,b])=>a+"–"+b).join(", "),"labNote"));
    base.annotate(t,box);
  }
  explain();
  return {config,explain,update,annotate};
}
