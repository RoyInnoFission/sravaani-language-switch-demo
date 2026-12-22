// Loaded only by --endpoint. The retained take and human markers never leave loopback.
function endpointLab($,getSaved,isBusy){
  const guides=[
    ["A · Short answers","confirmation","হ্যাঁ।  না।  ঠিক আছে।  ধন্যবাদ।  হবে।  পারব।","Answer one prompt at a time. Leave a distinct gap after each reply."],
    ["B · Unfinished thought","general","আমি কালকে … একজন ডাক্তার দেখাতে চাই।","Pause about a second at the dots. Mark only the end of the request."],
    ["C · Completed questions","question","ডাক্তার সেন কখন বসবেন?  আগামীকাল অ্যাপয়েন্টমেন্ট পাওয়া যাবে?  কত টাকা লাগবে?","Ask each question separately. Mark three ends."],
    ["D · Doctor correction","doctor","ডাক্তার সেন … মানে … ডাক্তার বিশ্বাসকে দেখাতে চাই।","Try না, আসলে or সংশোধন in place of মানে. Mark one handover."],
    ["E1 · Doctor name","doctor","ডাক্তার … সেন।","Answer the doctor-name prompt. Keep the title and surname together."],
    ["E2 · Date and time","datetime","আগামীকাল … না, পরশু সকাল দশটায়।","Give one corrected date and time. Also try কালকে or সকাল দশটায় alone."],
    ["E3 · Fictional number","phone","এক দুই তিন … চার পাঁচ ছয় … সাত আট নয় শূন্য।","Group the digits. Do not use an actual telephone number."],
    ["F · Longer description","description","আমি … আসলে … একটা রিপোর্ট দেখাতে চাই। গত সপ্তাহে … গত সপ্তাহে পরীক্ষা করিয়েছিলাম।","Also try two related symptoms followed by a request. Pause after each symptom and mark only the final handover."],
    ["G · Separate requests","general","আমি কালকে আসব।  [বিরতি]  কত টাকা লাগবে?","Leave about 1.2 s between distinct requests. Mark two boundaries."],
    ["H · Local speech / code switching","general","কাল appointment আছে কি?  রিপোর্টটা কখন मिलेगा?","Use your own Malda phrasing or natural language mix. Mark each intended handover."],
    ["B2 · Pause inside a time","general","আমার সকাল দশটার … সময় হলে ভালো হয়।","Keep the time and preference together."],
    ["B3 · Pause after a name","general","আমি ডাক্তার সেনের কাছে … নাম লেখাতে চাই।","Pause after the name. Mark one completed transaction."]
  ];
  const labels=["A · Existing adaptive","B · Fixed 600 ms","C · Smart Turn threshold","D · Acoustic and pace",
                "E · Expected reply","F · Bengali completion cues",
                "G · Hybrid Bengali conversational endpoint"];
  const types={general:"Open reply",confirmation:"Yes or no",question:"Question",doctor:"Doctor name",
    datetime:"Date or time",phone:"Telephone number",description:"Detailed description"};
  const tags={correct:"Correct endpoint",premature:"Premature endpoint",late:"Late endpoint",
    merged:"Incorrectly merged replies",fragmented:"Incorrectly fragmented reply",
    hesitation:"Correctly preserved hesitation",missing:"Missing words",recognition:"Recognition error",
    delay:"Processing or queue delay",correction:"Correction kept together"};
  document.body.classList.add("epLab");
  document.title="Bengali endpoint lab · 6B";
  document.querySelector("h1").textContent="Bengali endpoint lab";
  $("modeStatus").textContent="Phase 6B · Local only";
  $("trial").replaceChildren(...labels.map((v,i)=>new Option(v,"6"+String.fromCharCode(65+i))));
  $("architecture").hidden=true;
  document.querySelector('label[for="architecture"]').hidden=true;
  $("labSettings").hidden=true;
  $("scenario").replaceChildren(...guides.map(([v],i)=>new Option(v,i)));
  $("scenarioText").insertAdjacentHTML("afterend",`
    <p id="instruction" class="labNote"></p>
    <div class="labRow"><button id="nextGuide" type="button">Next prompt →</button></div>
    <label for="expected">Expected reply</label><select id="expected"></select>
    <div id="epPolicy" class="labNote"></div>`);
  const hypotheses={
    confirmation:"Stable short answers can close after 500–640 ms. Weak or changing drafts get more time.",
    question:"Strong acoustic completion can close after 500 ms. Listen for cuts at an unfinished clause.",
    doctor:"Allow 1–1.2 s for a correction. A title alone or a repair marker gets longer.",
    datetime:"Allow 1–1.2 s for a corrected date or time. A trailing repair marker extends this.",
    phone:"Protect digit groups until ten digits are plausible. Ambiguous counts wait 2.4–2.8 s.",
    description:"Use pace and earlier pauses to protect related clauses. A stable final request can close sooner.",
    general:"Balance acoustic completion with open clauses, time expressions and repairs."
  };
  function explain(){
    if($("integratedPanel"))return;
    const g=$("trial").value==="6G";
    $("epPolicy").hidden=!g;
    $("epPolicy").textContent=g?"G · "+hypotheses[$("expected").value]:"";
  }
  $("expected").addEventListener("change",explain);
  for(const [k,v] of Object.entries(types))$("expected").add(new Option(v,k));
  $("scenario").onchange=()=>{
    const [,kind,text,hint]=guides[$("scenario").selectedIndex];
    $("expected").value=kind;$("scenarioText").textContent=text;$("instruction").textContent=hint;explain();
  };
  $("scenario").onchange();
  $("nextGuide").onclick=()=>{
    $("scenario").selectedIndex=($("scenario").selectedIndex+1)%guides.length;
    $("scenario").onchange();
  };
  $("micVoiceStatus").parentElement.hidden=$("micIsolation").parentElement.hidden=true;
  $("labDetails").hidden=true;
  $("labDetails").insertAdjacentHTML("beforebegin",`
    <section class="panel epPanel" aria-label="Endpoint timeline">
      <div class="epHead"><strong>Turn timeline</strong><span id="epTime">0.00 s</span></div>
      <div class="epLegend"><span>Speech</span><span>Silence</span><span>Smart Turn</span><span>Detected</span><span>Intended</span><span>Empty endpoint</span></div>
      <canvas id="epCanvas" tabindex="0" aria-label="Audio timeline. Click to select a time or use the slider."></canvas>
      <input type="range" id="epCursor" min="0" max="0" value="0" step="1" aria-label="Review position">
      <div class="labRow"><button id="epPlay" disabled>Listen from cursor</button>
        <button id="epZero">Start of take</button><button id="epMark">Mark intended turn boundary</button>
        <button id="epUndo">Undo mark</button></div>
      <p class="labNote" id="epMarks"></p>
      <p class="labNote">Mark the end of speech, before the waiting silence. During capture the mark uses the current audio clock. Afterward, listen or scrub. Marks follow this take and save with each local rating. Use a fresh rating after editing marks.</p>
      <div class="labGrid" id="epCounts"></div>
      <p id="epBasis" class="labNote"></p>
      <div id="epWhy" class="labNote"></div>
      <div id="epDiff" class="labNote"></div><div class="labGrid" id="epStats"></div>
      <details class="labBox"><summary>Candidate decisions and scores</summary><div id="epLog"></div></details>
    </section>`);
  let session, audio, tick, cursor=0;
  const sec=x=>x==null?"—":(x/16000).toFixed(3)+" s";
  const ms=x=>x==null?"—":Math.round(x)+" ms";
  function evidence(e){
    return [types[e.context],"VAD "+sec(e.onset)+" → "+sec(e.offset),
      "Smart "+(e.score?.toFixed(3)??"—"),"draft "+(e.draft_flags?.join(", ")||"—"),
      "voice "+ms(e.voiced_ms),"entity "+(e.entity==null?"—":e.entity?"enabled":"off")+(e.number_state?" · "+e.number_state:""),
      e.pace_wpm==null?"pace —":Math.round(e.pace_wpm)+" wpm",
      "pauses "+(e.pauses?.map(ms).join(", ")||"—"),
      "other waits "+(e.alternatives?.map(([rule,time])=>rule+" "+ms(time)).join(", ")||"—")
    ].join(" · ");
  }
  function review(s,id,tags){
    if(session!==s)return;
    s.ratings.set(id,tags);draw();
  }
  function counts(detected){
    const ratings=Array.from(session?.ratings.values()||[]);
    const tally=tag=>ratings.length?ratings.filter(tags=>tags.includes(tag)).length:"—";
    const items={"Expected (marks)":session?.marks.length||"—","Detected":detected.length,
      "Premature":tally("premature"),"Merged":tally("merged"),"Fragmented":tally("fragmented"),
      "Empty events":detected.filter(e=>e.empty).length};
    const forced=session?.points.filter(e=>e.type==="end"&&e.forced).length||0;
    const key=JSON.stringify([items,forced,ratings.length]);
    if($("epCounts").dataset.key===key)return;
    $("epCounts").dataset.key=key;
    $("epCounts").replaceChildren(...Object.entries(items).map(([label,value])=>{
      const box=node("div");box.append(node("small",label),node("b",String(value)));return box;
    }));
    $("epBasis").textContent="Detected includes empty events. Manual stops excluded ("+forced+
      "). Premature, merged and fragmented count saved tags on "+ratings.length+" rated cards in this run.";
  }
  function draw(){
    const canvas=$("epCanvas"),w=canvas.clientWidth,h=106,r=window.devicePixelRatio||1;
    if(!w)return;
    canvas.width=w*r;canvas.height=h*r;
    const ctx=canvas.getContext("2d");ctx.scale(r,r);
    const total=session?.samples||0,scale=w/Math.max(1,total);
    ctx.fillStyle="#e4e9e8";ctx.fillRect(0,28,w,37);
    const line=(at,y,bottom,color,width=2)=>{
      ctx.fillStyle=color;ctx.fillRect(Math.min(w-width,at*scale),y,width,bottom-y);
    };
    for(const b of session?.speech||[]){
      ctx.fillStyle=b.tentative?"#75a99e":"#167461";
      ctx.fillRect(b.start*scale,28,Math.max(1,(b.end-b.start)*scale),37);
    }
    for(const e of session?.points||[]){
      if(e.type==="smart")line(e.through,15,28,"#bb6600",3);
      else if(e.type==="end"&&!e.forced)line(e.at,20,75,e.empty?"#b43219":"#1658c0",3);
    }
    for(const mark of session?.marks||[])line(mark,48,86,"#963da0",3);
    line(cursor,4,87,"#1b2629",1);
    ctx.fillStyle="#415553";ctx.font="12px system-ui";
    for(let i=0;i<=4;i++){
      ctx.textAlign=i===0?"left":i===4?"right":"center";
      ctx.fillText((total*i/64000).toFixed(1)+"s",w*i/4,102);
    }
    $("epCursor").max=total;$("epCursor").value=cursor;
    $("epTime").textContent=sec(cursor)+" / "+sec(total);
    $("epMarks").textContent="Intended ends · "+(session?.marks.map(sec).join(", ")||"none marked");
    const detected=session?.points.filter(e=>e.type==="end"&&!e.forced)||[];
    counts(detected);
    $("epDiff").textContent=session?.marks.length&&detected.length?
      "Nearest detected end to each mark (visual aid only) · "+session.marks.map(mark=>{
        const deltas=detected.map(e=>e.at-mark).sort((a,b)=>Math.abs(a)-Math.abs(b));
        return sec(mark)+" → "+(deltas[0]>0?"+":"")+ms(deltas[0]/16);
      }).join(", "):"";
    $("epPlay").disabled=isBusy()||!session||getSaved()?.id!==session.pair;
    $("epUndo").disabled=!session?.marks.length;
    $("epMark").disabled=!total;
    session?.plot?.(cursor,total);
  }
  function stop(){
    cancelAnimationFrame(tick);
    if(audio){audio.close().catch(()=>{});audio=null;}
    $("epPlay").textContent="Listen from cursor";
  }
  $("epPlay").onclick=async()=>{
    if(audio){stop();return;}
    const take=getSaved();
    if(!take||isBusy()||take.id!==session?.pair)return;
    if(cursor>=take.samples)cursor=0;
    const extracted=session?.listenExtracted?.();
    if(extracted)cursor=Math.max(cursor,session.activation);
    const ac=audio=new AudioContext(),offset=cursor;
    try{
      await ac.resume();if(ac!==audio)return;
      const b=ac.createBuffer(1,take.samples,16000),f=b.getChannelData(0);
      let i=0;for(const block of (extracted?[session.isolated.subarray(0,take.samples)]:take.blocks))for(const x of block)f[i++]=x/32768;
      const player=ac.createBufferSource();player.buffer=b;player.connect(ac.destination);
      const origin=ac.currentTime;player.start(origin,offset/16000);
      $("epPlay").textContent="Pause";
      const step=()=>{
        if(audio!==ac)return;
        cursor=Math.min(take.samples,offset+Math.round(16000*(ac.currentTime-origin)));
        draw();if(cursor<take.samples)tick=requestAnimationFrame(step);else stop();
      };step();
    }catch(e){stop();$("micStatus").textContent=e.message;}
  };
  const seek=n=>{if(!isBusy()){stop();cursor=Math.max(0,Math.min(session?.samples||0,Math.round(n)));draw();}};
  $("epZero").onclick=()=>seek(0);
  $("epCanvas").onclick=e=>seek(e.offsetX/$("epCanvas").clientWidth*(session?.samples||0));
  $("epCursor").oninput=e=>seek(+e.target.value);
  $("epMark").onclick=()=>{
    if(!session)return;
    const at=isBusy()?session.samples:cursor;
    if(at>0&&session.marks.length<120&&!session.marks.includes(at))session.marks.push(at);
    draw();
  };
  $("epUndo").onclick=()=>{session?.marks.pop();draw();};
  window.addEventListener("resize",draw);window.addEventListener("pagehide",stop);
  function begin(s,take){
    stop();session=s;cursor=0;
    if(s){
      s.ratings=new Map();s.marks=take?.marks||[];s.speech=[];s.points=[];
      s.kind=$("expected").value;
    }
    $("integratedPanel")?.dispatchEvent(new Event("resetTake"));
    $("epWhy").textContent="";$("epWhy").classList.remove("epEmpty");explain();
    $("epLog").replaceChildren();$("epStats").replaceChildren();draw();
  }
  function update(s,out){
    const d=out.timeline,now=performance.now();
    for(const frame of d.frames){
      s.speech=s.speech.filter(r=>r.start<frame.base);
      for(const r of s.speech)r.end=Math.min(r.end,frame.base);
      s.speech.push(...frame.windows);
    }
    for(const e of d.events){
      if(e.type!=="candidate")s.points.push(e);
      if(e.type==="smart")s.smart=e;
      if(e.type==="end"){
        s.end=e;
        $("epWhy").classList.toggle("epEmpty",!!e.empty);
        $("epWhy").textContent=(s.options.protected?.[0]||s.options.integrated?.[0]||s.options.endpoint[0])+" · "+types[e.context]+" · "+
          (e.forced?"Manual stop":e.reason+" selected "+ms(e.wait))+" · "+
          sec(e.at)+(e.empty?" · EMPTY · "+e.disposition:" · text returned")+
          (e.forced?"":" · "+(e.draft_flags?.join(", ")||"draft unavailable")+" · Smart "+(e.score?.toFixed(3)??"—"));
      }
      const details=e.type==="smart"?"score "+(e.score?.toFixed(3)??"—")+" · invoked at "+sec(e.through)+" · "+ms(e.cost):
        (e.forced?"manual stop":e.reason)+" · "+(e.thought||"—")+" · wait "+ms(e.wait);
      $("epLog").prepend(node("div",sec(e.at)+" · "+e.type+" · "+details+
        (e.type==="smart"?"":" · "+evidence(e))+
        (e.type==="end"?" · "+(e.empty?"EMPTY · ":"")+e.disposition+" · decision "+ms(e.compute_ms)+" · finalization "+ms(e.finalize_ms):""),"labNote"));
    }
    for(const t of out.cards){
      if(t.boundary?.offset!=null){
        if(t.text)t.delivery=now-s.origin-t.boundary.offset/16;
        t.queuedDelay=Math.max(0,now-s.roundTrip-s.origin-d.samples/16);
        if(t.text)s.delivery=t.delivery;
      }
    }
    const v=s.speech.at(-1),p=d.current?.offset!=null?d.current:s.end,j=s.smart;
    const stats={"Expected reply":types[s.kind],"VAD onset / offset":sec(v?.start)+" / "+sec(v?.end),
      "Silence since VAD":v?ms(Math.max(0,d.samples-v.end)/16):"—",
      "Last Smart Turn score":j?.score?.toFixed(3)??"—","Smart Turn input edge / work":sec(j?.through)+" / "+ms(j?.cost),
      "Selected wait":ms(p?.wait),"Reason":p?.reason||"—","Thought":p?.thought||"—",
      "Endpoint on audio clock":s.end?.forced?"manual stop":sec(s.end?.at),
      "Silence at boundary":ms(s.end?.silence),"Packet start to decision":ms(s.end?.compute_ms),
      "Decoder after decision":ms(s.end?.finalize_ms),"Last text after VAD":ms(s.delivery),
      "Browser queue":ms(s.queued/16),"Round trip":ms(s.roundTrip)};
    $("epStats").replaceChildren();
    for(const [label,value] of Object.entries(stats)){
      const box=node("div");box.append(node("small",label),node("b",value));$("epStats").append(box);
    }
    cursor=s.samples;draw();
  }
  function annotate(t,box){
    const b=t.boundary;
    if(!b)return;
    box.append(node("strong","Card "+t.id+" · "+types[b.context]));
    if(t.possible_correction_of!=null)box.append(node("strong",
      "Possible correction of card "+t.possible_correction_of+" · reconfirm before any action"));
    box.append(node("div",(b.empty?"EMPTY · "+b.disposition+" · ":"")+evidence(b),"labNote"));
    box.append(node("div",(b.forced?"Manual stop":sec(b.at)+" · "+b.reason+" · selected "+ms(b.wait))+" · "+b.thought+
      " · silence "+ms(b.silence)+" · packet alignment "+ms(b.packet_ms)+
      " · queue estimate "+ms(t.queuedDelay)+" · decision work "+ms(b.compute_ms)+
      " · finalization "+ms(b.finalize_ms)+" · text delivery "+ms(t.text?t.delivery:null),"labNote"));
  }
  draw();
  return {begin,update,annotate,draw,tags,stop,review,explain};
}
