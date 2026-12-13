#!/usr/bin/env python3
"""Compare one fixed Qwen4 visual fixture to its pinned oracle dumps."""
from array import array
from hashlib import sha256
from heapq import nlargest
from math import sqrt, isfinite
from pathlib import Path
import json, sys
D = Path(sys.argv[1])  # Rust trace directory
O = Path(sys.argv[2])  # oracle output directory
def load(path):
    x=array('f'); x.frombytes(path.read_bytes())
    if sys.byteorder != 'little': x.byteswap()
    assert all(map(isfinite,x)),path
    return x
def metric(a,b):
    n=len(a); assert n==len(b)
    d=[x-y for x,y in zip(a,b)]; mean=sum(d)/n
    norm=lambda x:sqrt(sum(v*v for v in x))
    return dict(n=n,exact=sum(x==y for x,y in zip(a,b)),max_abs=max(map(abs,d)),rmse=norm(d)/sqrt(n),mean_diff=mean,mean_centered_rmse=norm(v-mean for v in d)/sqrt(n),cosine=sum(x*y for x,y in zip(a,b))/norm(a)/norm(b))
def top(a,k): return nlargest(k,range(len(a)),key=a.__getitem__)
rs=[json.loads(x) for x in (D/'rust.jsonl').read_text().splitlines()]
get=lambda k:next(x for x in rs if x['name']==k)
rows=[tuple(map(int,x.split()[1:])) for x in (O/'oracle.stdout').read_text().splitlines() if x.startswith('ROW ')]
ids=get('qwen35.prompt_ids')['token_ids']; p=get('qwen35.mrope_positions')['usize_values']
assert len(ids) == 84 and ids.count(248056) == 64, "not the fixed 256x256 Qwen4 fixture"
assert get('qwen35.greedy_token_ids')['token_ids'][:2] == [760, 1330], "teacher-forced prefix differs"
assert [x[0] for x in rows]==ids
assert [i for row in rows for i in row[1:]]==p
print(f'Exact prompt/effective ID and M-RoPE agreement: {len(ids)} rows, {ids.count(248056)} image rows')
e0=4*2048; e1=68*2048
rust=load(Path(get('qwen35.embedding')['binary_path']))[e0:e1]
llama=load(O/'llama.projector.f32')
print('projector (encoder output)',metric(rust,llama))
decoder_image=O/'llama.decoder_image.f32'
if decoder_image.exists():
    print('actual decoder image input',metric(rust,load(decoder_image)))
for j in range(3):
    rust=load(Path(next(x for x in rs if x['name']=='qwen4.output_logits' and x['step']==83+j)['binary_path']))
    llama=load(O/f'llama.logits.{j}.f32'); a,b=top(rust,10),top(llama,10)
    same=set(a)&set(b); rmse=sqrt(sum(((rust[i]-rust[a[0]])-(llama[i]-llama[b[0]]))**2 for i in same)/len(same))
    print(j, metric(rust,llama), 'top5',a[:5],b[:5], 'top5_overlap',len(set(a[:5])&set(b[:5])), 'top10_overlap',len(same), 'top10_top1_centered_rmse',rmse)
    print('  top1 and top2 scores Rust and llama:',[(i,rust[i],llama[i]) for i in sorted(set(a[:2])|set(b[:2]))])
pix=D/'rust.pixels.hwc.f32'
if pix.exists():
    rgb=(D/'rust.rgb.u8').read_bytes(); assert rgb==(O/'llama.rgb.u8').read_bytes()
    print('RGB byte-exact',len(rgb),sha256(rgb).hexdigest())
    rust=load(pix); chw=load(O/'llama.pixels.chw.f32'); n=len(chw)//3
    llama=[chw[k*n+i] for i in range(n) for k in range(3)]
    print('pixels RGB-HWC',metric(rust,llama))
