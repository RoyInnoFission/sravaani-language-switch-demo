// Test the frontend's actual response checks, including out-of-order replies.
const assert=require("node:assert/strict");
const vm=require("node:vm");
const fs=require("node:fs");
const code=fs.readFileSync("playback/studio.js","utf8");
const box={};
vm.runInNewContext(code.slice(0,code.indexOf("async function request(")),box);
const s={id:"active-take",seq:120,processed:100};
function send(stage,overrides={},action="audio"){
  return box.accept(s,action,{session:s.id,action,sequence:120,stage,activation:100,
    samples:150,route:"VoxLock",...overrides});
}
assert.throws(()=>send("active"));
send("confirmed",{route:"raw",activation:null},"confirm");
send("active");
for(const stage of ["first","second","confirm","retry","confirmed"])
  assert.throws(()=>send(stage));
for(const bad of [{session:"old"},{sequence:119},{samples:101},{activation:110},{route:"raw"},{action:"start"}])
  assert.throws(()=>send("active",bad));
assert.equal(s.active,true);
send("active",{samples:500});
console.log("Studio stale replies, cross-session responses, unlocks and route changes rejected");
