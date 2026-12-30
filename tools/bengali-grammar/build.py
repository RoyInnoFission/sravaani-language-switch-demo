"""Build an offline edition. Optional input is the original OpenSLR 37 bn_in.zip."""
import hashlib, json, re, sys, unicodedata, zipfile
from pathlib import Path
here = Path(__file__).resolve().parent
words = set()
if len(sys.argv)>2:
    source = Path(sys.argv[2])
    with source.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != '0ffc5a079ed83d5c2e69b9fe16aed6a1bb61d7d5140cfec6394576469d4d8ca5':
            raise ValueError('Expected the reviewed OpenSLR 37 bn_in.zip')
    with zipfile.ZipFile(source) as z:
        for line in z.read('line_index.tsv').decode().splitlines():
            words.update(re.findall('[অ-হড়ঢ়য়ৎ][অ-হড়ঢ়য়ৎািীুূৃেৈোৌ্ৎংঃঁ়]{1,}',unicodedata.normalize('NFC',line.split('\t',1)[1])))
html=(here/'index.html').read_text(encoding="utf8")
for name in ('grammar','examples'):
    html=html.replace(f'<script src="{name}.js"></script>', '<script>\n'+(here/(name+'.js')).read_text(encoding="utf8")+'</script>')
Path(sys.argv[1]).write_text(html.replace('const vocab=[]','const vocab='+json.dumps(sorted(words),ensure_ascii=False)), encoding="utf8")
print(len(words),'unique transcript forms')
