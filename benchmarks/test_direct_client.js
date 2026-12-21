// Run with node benchmarks/test_direct_client.js from the repository root.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const js = fs.readFileSync("playback/mic.js","utf8");
const audio = [], ui = {micDraft:{}, micCaption:{}, micEmpty:{}};
const current = {draftQueue:[], draftSamples:0, draftSeq:0, draftWords:[], exclusions:[]};
current.captureStartMs = performance.now();
const sandbox = {current, performance, focus:true, classic:false, rate:16000, el:id=>ui[id], message:t=>assert.fail(t),
  request:async (s, action, buffer)=>{
    audio.push([action,buffer.byteLength,s.draftSeq]);
    return {replace_from:0,rows:[{start:0,text:"first"},{start:1900,text:"other"}]};
  }};
vm.runInNewContext(js.slice(js.indexOf("  function queueDraft"),js.indexOf("  async function pump(")),sandbox);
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
  current.normalCaption=true;
  current.preview=null;
  ui.micCaption.textContent="";
  sandbox.paintDraft(current);
  assert.equal(ui.micCaption.textContent,"");
  current.normalCaption=false;
  current.turns.push({id:1,endpoint_s:1});
  current.draftWords=[{start:0,text:"old"},{start:22000,text:"second"},{start:42000,text:"third"}];
  current.committed=[{start:1.2,end:1.7}];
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
})().catch(e=>{console.error(e);process.exitCode=1;});
