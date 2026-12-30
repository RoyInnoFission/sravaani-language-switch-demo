function createGrammar(rows, vocabulary=[]) {
  const norm=s=>s.normalize('NFC').replace(/[\u200b-\u200d\ufeff]/g,'').trim()
  const letters=/^[অ-ঔক-হড়ঢ়য়ৎ][অ-ঔক-হড়ঢ়য়ৎািীুূৃেৈোৌ্ৎংঃঁ়]*$/u
  const signs={'অ':'','আ':'া','ই':'ি','ঈ':'ী','উ':'ু','ঊ':'ূ','ঋ':'ৃ','এ':'ে','ঐ':'ৈ','ও':'ো','ঔ':'ৌ'}
  const consonant=c=>/[ক-হয়ড়ঢ়]/u.test(c||'')
  const voiced=c=>c in signs || 'গঘঙজঝঞডঢণদধনবভমযরলহ'.includes(c)
  const vowelRules=[
    ['অআ','অআ','আ'],['অআ','ইঈ','এ'],['অআ','উঊ','ও'],['অআ','ঋ','অর্'],
    ['অআ','এঐ','ঐ'],['অআ','ওঔ','ঔ'],['ইঈ','ইঈ','ঈ'],['উঊ','উঊ','ঊ']
  ]
  const special=new Map([
    ['সম্ কৃতি',['সংস্কৃতি','ব্যঞ্জনসন্ধি','ম্ → ং এবং স্ যুক্ত হয়েছে']],
    ['গো অক্ষ',['গবাক্ষ','নিপাতনে সিদ্ধ সন্ধি','প্রচলিত ব্যতিক্রম, গো → গব্ এবং অ → আ']],
    ['বন পতি',['বনস্পতি','নিপাতনে সিদ্ধ সন্ধি','মাঝে স্ যুক্ত হয়েছে']],
    ['বাচঃ পতি',['বাচস্পতি','বিসর্গসন্ধি','ঃ → স্']]
  ])
  function join(a,b){
    const exception=special.get(a+' '+b)
    if(exception){
      const [word,kind,rule]=exception
      return {word,kind,rule}
    }
    if(['ত্রি ফল','পঞ্চ বট'].includes(a+' '+b))
      return {word:a+b+(a==='ত্রি'?'া':'ী'),kind:'সমাসান্ত প্রত্যয়',rule:'সমাহার বোঝাতে শেষে '+(a==='ত্রি'?'আ':'ঈ')+' যুক্ত হয়েছে'}
    const x=a.at(-1), y=b[0], base=a.slice(0,-1), tail=b.slice(1)
    const result=(word,kind,rule)=>({word:norm(word),kind,rule})
    const v=Object.keys(signs).find(k=>signs[k]===x) || (consonant(x)?'অ':x)
    const stem=consonant(x)?a:base
    const attach=(s,t)=>s+(t[0] in signs?signs[t[0]]+t.slice(1):'্'+t)
    if(y in signs && v in signs && (!(x in signs)||a.length===1)){
      if('এঐওঔ'.includes(v)){
        const glide={'এ':'য','ঐ':'ায','ও':'ব','ঔ':'াব'}[v]
        return result(stem+glide+signs[y]+tail,'স্বরসন্ধি',v+' → '+(glide.startsWith('া')?'আ':'অ')+glide.at(-1)+'্')
      }
      const merged=vowelRules.find(([p,q])=>p.includes(v)&&q.includes(y))?.[2]
      if(merged){
        const out=x in signs?merged:signs[merged[0]]+merged.slice(1)
        return result(stem+out+tail,'স্বরসন্ধি',v+' + '+y+' → '+merged)
      }
      if('ইঈউঊঋ'.includes(v)){
        const glide='ইঈ'.includes(v)?'য':'উঊ'.includes(v)?'ব':'র'
        return result(stem+(x in signs?'':'্')+glide+signs[y]+tail,'স্বরসন্ধি',v+' → '+glide+'্, পরের স্বর যুক্ত হয়েছে')
      }
    }
    if(x==='ঃ'){
      const p=base.at(-1)
      let out
      if('চছ'.includes(y)) out='শ্'+b
      else if('তথ'.includes(y)) out='স্'+b
      else if('কখপফ'.includes(y) && 'িু'.includes(p)) out='ষ্'+b
      else if(['নমঃ','পুরঃ','তিরঃ'].includes(a)&&y==='ক') out='স্'+b
      if(out) return result(base+out,'বিসর্গসন্ধি','ঃ + '+y+' → '+out.slice(0,3))
      if(voiced(y)&&'িু'.includes(p)&&y!=='র') return result(base+attach('র',b),'বিসর্গসন্ধি','বিসর্গ র্ হয়েছে')
      if(consonant(p)&&(y==='অ'||(!(y in signs)&&voiced(y))))
        return result(base+'ো'+(y==='অ'?tail:b),'বিসর্গসন্ধি','অঃ → ও'+(y==='অ'?' এবং পরের অ লোপ পেয়েছে':''))
    }
    if(x==='ৎ'||x==='্'){
      const c=x==='ৎ'?'ত':base.at(-1), root=x==='ৎ'?base:base.slice(0,-1)
      if(c==='ত'&&y==='শ') return result(root+'চ্ছ'+tail,'ব্যঞ্জনসন্ধি','ৎ + শ → চ্ছ')
      if(c==='ম' && consonant(y)){
        const nose='চছজঝ'.includes(y)?'ঞ্':'টঠডঢ'.includes(y)?'ণ্':'তথদধন'.includes(y)?'ন্':'পফবভম'.includes(y)?'ম্':'ং'
        return result(root+nose+b,'ব্যঞ্জনসন্ধি','ম্ → '+nose)
      }
      const repl=c==='ত'?({'চ':'চ','ছ':'চ','জ':'জ','ন':'ন','ম':'ন','ল':'ল','ট':'ট','হ':'দ'}[y] || (voiced(y)?'দ':null)):
        voiced(y)?({'ক':'গ','ট':'ড','প':'ব'}[c]):null
      if(repl) return result(root+attach(repl,c==='ত'&&y==='হ'?'ধ'+tail:b),'ব্যঞ্জনসন্ধি',c+'্ + '+y+' → '+attach(repl,c==='ত'&&y==='হ'?'ধ':y))
    }
    return result(a+b,'সরাসরি যোগ','এই নিয়মগুলিতে সীমায় ধ্বনির পরিবর্তন পাওয়া যায়নি')
  }
  const roots=new Set([...vocabulary,...rows.flatMap(r=>[r.word,...r.parts])].map(norm))
  // Index by the part guaranteed to survive a boundary change.
  const index=new Map()
  for(const a of roots){
    if(a.length<2||!letters.test(a))continue
    const k=a.slice(0,a.endsWith('্')?-2:-1)
    if(!index.has(k))index.set(k,[])
    index.get(k).push(a)
  }
  function analyse(input){
    const s=norm(input).replace(/\s*[-+–—‐‑]\s*/g,' ').replace(/\s+/g,' ')
    const parts=s.split(' ')
    if(s.length>96||parts.length>2||!parts.every(p=>letters.test(p))) return {error:'একটি বাংলা শব্দ বা দুটি পদ লিখুন। যেমন বিদ্যা + আলয়।'}
    const pair=parts.length===2
    const known=rows.filter(r=>pair?r.parts.join(' ')===s:r.word===s)
    const readings=known.map(r=>({...join(...r.parts),...r}))
    if(readings.length)return {status:'example',readings}
    if(pair){
      const joined=join(...parts)
      const options=[{...joined,parts}]
      if(joined.word!==parts.join(''))options.push({word:parts.join(''),parts,kind:'সন্ধি ছাড়া',rule:'পাশাপাশি লেখা হলে এই রূপ হয়'})
      return {status:'candidate',readings:options}
    }
    const seen=new Set()
    for(let i=0;i<s.length;i++)for(const a of index.get(s.slice(0,i))||[]){
      for(let j=i;j<=Math.min(i+4,s.length);j++){
        const rest=s.slice(j)
        for(const b of [rest,...Array.from('অআইঈউঊঋএঐওঔহ',c=>c+rest)]){
          if(b.length<2||!roots.has(b)||seen.has(a+' '+b))continue
          const m=join(a,b)
          if(m.word!==s&&a+b!==s)continue
          seen.add(a+' '+b)
          readings.push({...(m.word===s?m:{word:s,kind:'সরাসরি যোগ',rule:'দুটি অংশ পাশাপাশি আছে'}),parts:[a,b]})
        }
      }
    }
    return {status:readings.length?'candidate':'unknown',readings}
  }
  return {analyse,join}
}
if(typeof module!=='undefined')module.exports=createGrammar
