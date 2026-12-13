from pathlib import Path
from struct import unpack, unpack_from
import json, sys
# Optional third argument selects an alternate oracle batching run.
p=Path(sys.argv[1]); d=Path(sys.argv[2]); keys={'ngram_size','heads_per_ngram','eos_token_id','image_token_id','layer_multipliers','head_offsets','head_vocab_sizes'}
def meta(f):
    prefix='qwen4exp.ple.'
    valuefmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
    bytesize={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def u32(): return unpack('<I', f.read(4))[0]
    def u64(): return unpack('<Q', f.read(8))[0]
    def string(read):
        n=u64()
        if read: return f.read(n).decode('utf-8')
        f.seek(n,1)
    def value(t, read):
        if t==8: return string(read)
        if t==9:
            sub,n=u32(),u64()
            if not read and sub in bytesize:
                f.seek(n*bytesize[sub],1); return
            if read: return [value(sub,True) for _ in range(n)]
            for _ in range(n): value(sub,False)
            return
        n=bytesize[t]
        if read: return unpack('<'+valuefmt[t],f.read(n))[0]
        f.seek(n,1)
    assert f.read(4)==b'GGUF' and u32()==3
    u64(); nk=u64(); v={}
    for _ in range(nk):
        k=string(True); take=k.startswith(prefix) and k[len(prefix):] in keys; x=value(u32(),take)
        if take: v[k[len(prefix):]]=x
        if set(v)==keys: return v
    raise AssertionError(set(v))
with p.open('rb') as f: v=meta(f)
tr=[json.loads(line) for line in (d/'rust.jsonl').read_text().splitlines()]; ids=next(o['token_ids'] for o in tr if o['name']=='qwen35.prompt_ids')+[760,1330]
eos=v['eos_token_id']; mult=v['layer_multipliers']; offsets=v['head_offsets']; vocabs=v['head_vocab_sizes']; n=v['ngram_size']; per=v['heads_per_ngram']; h=(n-1)*per
assert n==3

def get_rows(ctx):
    rows=[]
    for length in range(2,n+1):
        mixed=0
        for j in range(length): mixed^=(ctx[j]*mult[j])&((1<<64)-1)
        for head in range((length-2)*per,(length-1)*per): rows.append(mixed%vocabs[head]+offsets[head])
    return rows

def window(i):
    ctx=[ids[i]]; cut=False
    for s in range(1,n):
        tid=ids[i-s] if i>=s and not cut else eos
        cut |= tid==eos
        ctx.append(eos if cut else tid)
    return ctx

oracle = Path(sys.argv[3]) if len(sys.argv) > 3 else d / 'ple'
files=sorted(oracle.glob('llama.ple.*.i32'), key=lambda f:int(f.name.split('.')[2])); assert files
actual=[]; chunks=[]
for f in files:
    data=f.read_bytes(); r=unpack(f'<{len(data)//4}i',data)
    chunks.append(len(r)//h); assert len(r)%h==0
    actual.extend([list(r[i:i+h]) for i in range(0,len(r),h)])
assert len(actual)==len(ids),(chunks,len(actual),len(ids))
print('Oracle PLE chunk rows',chunks,'hash rows per token',h)
rust_records = [entry for entry in tr if entry["name"] == "qwen4.ple_rows"]
rust = []
for entry in rust_records:
    count, heads = entry["shape"]
    assert heads == h and len(entry["usize_values"]) == count * h
    rust.extend(entry["usize_values"][i:i+h] for i in range(0, count*h, h))
if rust:
    assert len(rust) == len(ids), (len(rust), len(ids))
    print("Using actual Rust PLE gather indices")
else:
    print("Using rehosted Rust PLE hash; to capture actual indices enable qwen4.ple_rows")
failed=[]
for i,row in enumerate(actual):
    ctx=window(i); expected=rust[i] if rust else get_rows(ctx)
    if expected!=row:
        failed.append(i)
        print('row',i,'Rust token-history window',ctx,'differing heads',sum(a!=b for a,b in zip(expected,row)), 'observed heads 0,8', row[0],row[8], 'expected',expected[0],expected[8])
for i,candidate in [(36,[248056,248053,198]),(37,[248056,248056,248053])]:
    if i not in failed:
        continue
    print('row',i,'candidate',candidate,'exact fit',get_rows(candidate)==actual[i])
print('PLE mismatch rows', failed)
