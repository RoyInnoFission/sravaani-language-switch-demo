// Compile only reviewed name-forming combinations. Never import a general
// dictionary, ASR vocabulary or a roster of patients into the booking flow.
const g = require('./grammar')(require('./examples'))
const groups = [
  ['সোম সৌম্য শুভ নয়ন সু রণ জয় দেব রাজ অনু', 'দীপ'],
  ['সৌম্য সোম শুভ', 'দ্বীপ'],
  ['মহা নর দেব রবি সুর শুভ ধীর বীর জিত রাজ', 'ইন্দ্র'],
  ['গিরি জগৎ রমা মহা গণ উমা দেব লোক', 'ঈশ'],
  ['মনঃ', 'জ রমা হর'],
  ['নিঃ', 'মল ভয়'],
  ['অরুণ নীল শুভ চন্দ্র', 'আভ'],
  ['সু', 'প্রিয়া ব্রত জয় মিতা'],
  ['সম্', 'জয় চয় গীতা বরণ'],
  ['উৎ', 'জ্বল'],
  ['দিক্', 'অন্ত'],
  ['দেব', 'আশিস আশীষ'],
  ['নীল', 'কণ্ঠ কমল পদ্ম'],
  ['চন্দ্র', 'মুখী'],
  ['সত্য', 'জিৎ জিত'],
]
const lines=[]
for(const [lefts,rights] of groups)for(const l of lefts.split(' '))for(const r of rights.split(' ')){
  const {word,kind}=g.join(l,r)
  lines.push([word,l,r,kind].join('\t').normalize('NFC'))
}
process.stdout.write(lines.sort().join('\n')+'\n')
