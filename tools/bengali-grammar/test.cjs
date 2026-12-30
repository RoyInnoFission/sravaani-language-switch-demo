const assert=require('node:assert/strict')
const rows=require('./examples'),create=require('./grammar')
const g=create(rows,['সমুদ্র','তীর','হৃদয়','অরণ্য','বন্য','প্রাণী','ঈশ্বর','লোক','উন্নয়ন'])
for(const r of rows){
  assert.equal(g.join(...r.parts).word,r.word)
  for(const q of [r.word,r.parts.join(' + '),r.parts.join('-')]){
    const a=g.analyse(q)
    assert.equal(a.status,'example',q)
    assert(a.readings.some(m=>m.word===r.word&&m.meaning===r.meaning),q)
  }
}
assert.equal(new Set(rows.map(r=>r.type).filter(Boolean)).size,6)
assert.equal(g.analyse('নীলকণ্ঠ').readings.length,2)
for(const [p,q,w] of [['সমুদ্র','তীর','সমুদ্রতীর'],['লোক','ঈশ্বর','লোকেশ্বর'],['লোক','উন্নয়ন','লোকোন্নয়ন'],['সু','উক্তি','সূক্তি'],['উৎ','বেগ','উদ্বেগ'],['নিঃ','জন','নির্জন'],['মহা','ঐশ্বর্য','মহৈশ্বর্য']]){
  const res=g.analyse(p+' + '+q)
  assert.equal(res.status,'candidate')
  assert.equal(res.readings[0].word,w.normalize('NFC'))
  assert.equal(res.readings[0].type,undefined)
  if(['লোক','সমুদ্র'].includes(p)) assert(g.analyse(w).readings.some(r=>r.parts.join(' ')===(p+' '+q).normalize('NFC')))
}
assert.equal(g.analyse('বি\u200dদ্যালয়').status,'example')
assert.equal(g.analyse('অজঝফ').status,'unknown')
for(const s of ['','+','ক+','<script>','৫৭','a','আ + ব + ক','ক'.repeat(97)])assert(g.analyse(s).error,s)
console.log(rows.length,'readings verified in both directions. Additional boundary, ambiguity and input tests passed.')
