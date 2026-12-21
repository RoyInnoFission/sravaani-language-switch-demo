// Run with node benchmarks/test_direct_client.js from the repository root.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const js = fs.readFileSync("playback/mic.js","utf8");
const audio = [], ui = {micDraft:{}, micCaption:{}, micEmpty:{}, micKeptCount:{}, micHeldCount:{}};
const current = {draftQueue:[], draftSamples:0, draftSeq:0, draftWords:[], exclusions:[]};
current.captureStartMs = performance.now();
const sandbox = {current, performance, focus:true, classic:false, rate:16000, el:id=>ui[id], message:t=>assert.fail(t),
  request:async (s, action, buffer)=>{
    audio.push([action,buffer.byteLength,s.draftSeq]);
    return {replace_from:0,rows:[{start:0,text:"first"},{start:1900,text:"other"}]};
  }};
vm.runInNewContext(js.slice(js.indexOf("  function tracePacket"),js.indexOf("  async function pump(")),sandbox);
(async ()=>{
  for(let i=0;i<26;i++) sandbox.queueDraft(current,new Int16Array(320));
  current.flushed=true;
  sandbox.queueDraft(current);
  await current.draftWork;
  assert.deepEqual(audio,[["draft",15360,0],["draft-end",1280,1]]);
  assert.equal(ui.micCaption.textContent,"first other");
  current.exclusions=[[1800,2100]];
  sandbox.paintDraft(current);
  current.exclusions=[];
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"first");
  assert.equal(ui.micDraft.hidden,false);
  sandbox.classic=true;
  current.flushed=false;
  current.turns=[];
  current.preview={text:"normal"};
  ui.micCaption.textContent="normal";
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"normal");
  current.preview=null;
  current.draftThrough=2000;
  ui.micCaption.textContent="";
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"first");
  const revise={draftWords:["a","longer","spoken","phrase"].map((text,i)=>({start:i*4000,text}))};
  sandbox.reviseDraft(revise,{replace_from:0,rows:[{start:0,text:"a"},{start:20000,text:"next"}]});
  assert.equal(revise.draftWords.map(w=>w.text).join(" "),"a longer spoken phrase next");
  assert.equal(sandbox.shortened("one two three","one two four"),false);
  sandbox.trackReading(revise,{preview_turn_id:4,live_preview:{text:"please check all these words"}});
  sandbox.trackReading(revise,{preview_turn_id:4,live_preview:{text:"please"}});
  assert.equal(revise.preview.text,"please check all these words");
  sandbox.trackReading(revise,{turns:[{id:4}],preview_turn_id:5,live_preview:{text:"yes"}});
  assert.equal(revise.previousReading.id,4);
  assert.equal(revise.activeReading.text,"yes");
  const example = {turn:{raw_ctc:{text:"यह एक पूरा वाक्य था"}},words:{removeAttribute(){}},
    original:"ক খ", ranges:[{start:0,end:2}]};
  sandbox.reconcileTurn(revise, example);
  assert.equal(example.words.textContent,"a longer spoken phrase next");
  revise.draftWords=[];
  sandbox.reconcileTurn(revise,example);
  assert.equal(example.words.textContent,"यह एक पूरा वाक्य था");
  example.marker={hidden:true};
  example.preview="please check all these words";
  sandbox.reconcileTurn(revise,example);
  assert.equal(example.words.textContent,example.preview);
  assert.equal(example.marker.hidden,false);
  example.turn.receipt=true;
  example.words.textContent="verified";
  sandbox.reconcileTurn(revise,example);
  assert.equal(example.words.textContent,"verified");
  current.turns.push({id:1,endpoint_s:1});
  current.draftWords=[{start:0,text:"old"},{start:22000,text:"second"},{start:42000,text:"third"}];
  current.committed=[{start:0,end:1},{start:1.2,end:1.7}];
  current.draftThrough=45000;
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"third");
  current.draftWords=[];
  for(let i=0;i<210;i++) {
    sandbox.queueDraft(current,new Int16Array(7680));
    await current.draftWork;
    assert.equal(audio.at(-1)[0],"draft");
  }
  current.flushed=true;
  sandbox.queueDraft(current);
  await current.draftWork;
  assert.equal(audio.at(-1)[0],"draft-end");
  assert.equal(current.draftSamples,0);
  ui.micCaption.textContent="";
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"");
  // Simulate an unconfirmed reply long after turn 1. A normal result
  // supersedes it, while the last short reply survives Stop.
  sandbox.node = (tag,text)=>({textContent:text,dataset:{},children:[],
    append(...kids){this.children.push(...kids);},
    remove(){ui.micTurns.children=ui.micTurns.children.filter(r=>r!==this);}});
  ui.micTurns={children:[],insertBefore(r,b){
    this.children.splice(b?this.children.indexOf(b):this.children.length,0,r);
  }};
  current.draftThrough=115*16000;
  current.draftWords=[{start:100*16000,text:"return"},{start:114.8*16000,text:"short"}];
  sandbox.paintDraft(current);
  assert.equal(ui.micTurns.children[0].children[1].textContent,"return");
  assert.equal(ui.micCaption.textContent,"short");
  current.committed.push({start:99,end:101});
  current.finished=true;
  sandbox.paintDraft(current);
  assert.equal(ui.micTurns.children.length,1);
  assert.equal(ui.micTurns.children[0].children[1].textContent,"short");
  current.exclusions=[[114*16000,115*16000]];
  sandbox.paintDraft(current);
  assert.equal(ui.micTurns.children.length,0);
})().catch(e=>{console.error(e);process.exitCode=1;});
