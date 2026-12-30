"""On the same deliberate mistakes: does each model write what was said, or the
text? The recordings stay on this PC.

    python train/tradeoff.py
"""
import sys,json,time
sys.path.insert(0, 'src')
from pathlib import Path
import numpy as np, torch
import predict, drills, judge, quranic_phonemizer as qp
from forms import word_forms
from train_student import heard_at
from simple import simple
W=qp.Phonemizer(riwayah='warsh'); cache={}
E=Path('out/errorset'); said=json.load(open(E/'said.json',encoding='utf8')); rows=[json.loads(l) for l in open(E/'index.jsonl',encoding='utf8')]
small=judge.Small('out/models/clean-12000')
big,vocab,ex=predict.load_model('out/models/step6000'); big=big.half().cuda()
score={}; t0=time.time(); n=0
def ayat(ref):
    a,b=ref.split('-') if '-' in ref else (ref,ref); s,x=map(int,a.split(':')); _,y=map(int,b.split(':'))
    return [f'{s}:{k}' for k in range(x,y+1)]
for r in rows:
    ops=said.get(r['id'],{}).get('ops') or []
    if not ops: continue
    words=[]
    for a in ayat(r['ref']): words+=cache.setdefault(a,drills.base_words(word_forms(W,a)))
    want=[]; spots=[]
    for w in words:
        mine=[o for o in ops if o['ref']==w['ref']]
        toks=drills.with_ops(w['tokens'],mine) 
        for o in mine:
            if not o['to'] or not o['from'] or ' ' in o['to'] or o['to'] not in toks: continue
            at=[i for i,t in enumerate(toks) if t==o['to']]; spots.append((len(want)+min(at,key=lambda i:abs(i-o['i'])),o))
        want+=toks
    if not spots: continue
    wave=predict.read_audio(E/r['audio']); n+=1
    for name,h in (('big',predict.transcribe(big,vocab,ex,wave,'cuda')),('small',small.read(wave))):
        got=[t for t in h.split() if t!='|']
        for i,o in spots:
            g=heard_at(want,got,i) or ''
            f=lambda t:' '.join(simple([t])) if t else ''
            kind='imala' if 'ɛ:' in (o['from'],o['to']) else 'letters'
            k='said' if f(g)==f(o['to']) and (kind!='imala' or g==o['to']) else 'text' if f(g)==f(o['from']) or g==o['from'] else 'other'
            score.setdefault((name,kind),{}).setdefault(k,[]).append((r['id'],o['from'],o['to'],g))
for k,v in sorted(score.items()): print(k,{a:len(b) for a,b in v.items()})
print('clips',n)
