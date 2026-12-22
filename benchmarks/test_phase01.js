// Run with node benchmarks/test_phase01.js. No microphone or patient data.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const code = fs.readFileSync("playback/mic-worklet.js","utf8");
for (const sampleRate of [16000,44100,48000]) {
  let Worklet;
  const blocks = [];
  vm.runInNewContext(code, {
    sampleRate, AudioWorkletProcessor:class {
      constructor() { this.port = {postMessage:m=>blocks.push(m)}; }
    }, registerProcessor:(name,impl)=>Worklet=impl
  });
  const w = new Worklet();
  const input = new Float32Array(sampleRate+sampleRate/100).fill(.25);
  for (let i=0;i<input.length;i+=128) w.process([[input.slice(i,i+128)]]);
  w.port.onmessage({data:"stop"});
  w.port.onmessage({data:"stop"});
  const end = blocks.pop();
  assert.equal(end.end,true);
  assert.equal(end.samples,16160);
  let count = 0;
  for (const b of blocks) {
    assert.equal(b.offset,count);
    const out = new Int16Array(b.pcm);
    assert.ok(out.every(x=>x===8192));
    count += out.length;
  }
  assert.equal(count,16160);
}
const mic = fs.readFileSync("playback/mic.js","utf8");
const functions = mic.slice(mic.indexOf("function take("),mic.indexOf("async function begin("));
for (const retention of [false,true]) {
  let timer, elapsed, failures = 0;
  const draftParts = [];
  const s = {retention,listening:true,node:{port:{postMessage(){}}},
    media:{getTracks:()=>[]}, samples:0, queued:0, queue:[]};
  const noop = ()=>{};
  const ctx = {current:s, rate:16000, corrections:false, setTimeout:(f,t)=>{timer=f;elapsed=t;},
    message:noop,button:noop,stage:noop,paintProgress:noop,freeDevice:noop,pump:noop,
    queueDraft:(session,part)=>draftParts.push(part ? part.length : "end"),targetOnly:false,
    abandon:()=>failures++,el:()=>({}),lag:noop,performance};
  vm.runInNewContext(functions,ctx);
  ctx.stop(s);
  // Deliver a partial block after the legacy one second fallback.
  if (elapsed<=1100) timer();
  if (!retention) {
    assert.equal(s.flushed,true);
    assert.deepEqual(draftParts,["end"]);
    continue;
  }
  assert.ok(!s.flushed);
  ctx.take(s,{data:{offset:0,pcm:new Int16Array(97).buffer,peak:.2}});
  ctx.take(s,{data:{end:true,samples:97}});
  assert.equal(s.flushed,true);
  assert.equal(s.queued,97);
  assert.deepEqual(draftParts,[97,"end"]);
  assert.equal(failures,0);
  ctx.take(s,{data:{offset:0,pcm:new Int16Array(97).buffer}});
  assert.equal(failures,1);
  assert.equal(s.queued,97);
}
console.log("Worklet sample clocks, stop drain and discontinuity checks passed");
