"""Estimate GPU weight residency for Qwen2.5 by parsing all verified shards."""
import ctypes as c,json,os,re,sys,subprocess
from pathlib import Path
from collections import Counter
class Params(c.Structure):
    _fields_=[('no_alloc',c.c_bool),('ctx',c.c_void_p)]
lib=c.CDLL(str(Path(os.environ['B'])/'libggml-base.so'))
P=c.c_void_p
I=c.c_int64
def fn(name, ret,*types):
    f=getattr(lib,'gguf_'+name)
    f.restype=ret
    f.argtypes=types
    return f
load=fn('init_from_file',P,c.c_char_p,Params)
nt=fn('get_n_tensors',I,P)
name=fn('get_tensor_name',c.c_char_p,P,I)
size=fn('get_tensor_size',c.c_size_t,P,I)
free=fn('free',None,P)
key=sys.argv[1]
items=json.loads(Path(__file__).with_name('models.json').read_text())[key]
layers=Counter()
for item in items:
    f=Path('models')/key/item['name']
    assert f.stat().st_size==item['size']
    ctx=load(bytes(f),Params(True,None))
    assert ctx
    for i in range(nt(ctx)):
        n=name(ctx,i).decode()
        if n.startswith('token_embd.'):continue
        m=re.match(r'blk\.(\d+)\.',n)
        if not m: assert n.startswith(('output.','output_norm.')),n
        layers[int(m.group(1)) if m else 1000]+=size(ctx,i)
    free(ctx)
available=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))
# Leave room for CUDA context, KV, compute buffers and active desktop.
reserve=410
weights=sum(layers.values())
n=len(layers)
selected=n
limit=int(sys.argv[2]) if len(sys.argv)>2 else n
placed=weights
for i in range(n-1):
    if selected<=limit and placed/(1<<20)+reserve<=available:break
    placed-=layers[i]
    selected-=1
assert selected>=n-4 and placed/(1<<20)+reserve<=available
out=Path(os.environ['O'])/key
out.mkdir(exist_ok=True,parents=True)
(out/'placement.json').write_text(json.dumps(dict(free_MiB=available,reserve_MiB=reserve,
    eligible_weight_MiB=round(weights/(1<<20),2),selected_weight_MiB=round(placed/(1<<20),2),
    eligible_layers=n,selected_layers=selected),indent=2)+'\n')
print(99 if selected==n else selected)
