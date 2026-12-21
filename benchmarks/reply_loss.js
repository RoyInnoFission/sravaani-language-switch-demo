// Synthetic classic packets. Run with node benchmarks/reply_loss.js
const fs = require('node:fs'), vm = require('node:vm');
const js = fs.readFileSync('playback/mic.js','utf8');
const client = {classic:true, rate:16000};
vm.runInNewContext(js.slice(js.indexOf('  function queueDraft'), js.indexOf('  async function pump(')),client);
const draftWords = ['please','check','the','number','again'].map((text,i)=>({start:i*4000,text}));
const s = {turns:[{id:1,endpoint_s:2}], committed:[{start:.5,end:1.2}],draftWords,exclusions:[]};
const entry = {turn:s.turns[0],ranges:s.committed,original:'ক খ',words:{removeAttribute(){}}};
client.reconcileTurn(s,entry);
const outside = client.remainingWords(s).length;
s.exclusions=[[8000,12000]];
entry.preview='please check the number again';
s.draftWords=s.draftWords.filter(w=>w.start!==8000);
client.reconcileTurn(s,entry);
const resurrected=entry.words.textContent.split(' ').includes('the');
console.log({outside,resurrected});
