"""Read GGUF tensor metadata only, for the measured layer split on this PC."""
from pathlib import Path
import ctypes as c,json,os,re,sys,collections
spec=json.loads(Path(__file__).with_name('models.json').read_text())
class Params(c.Structure):
    _fields_=[('no_alloc',c.c_bool),('ctx',c.c_void_p)]
lib=c.CDLL(str(Path(os.environ['B'])/'libggml-base.so'))
P=c.c_void_p;I=c.c_int64
def fn(name, ret,*types):
    f=getattr(lib,'gguf_'+name);f.restype=ret;f.argtypes=types;return f
load=fn('init_from_file',P,c.c_char_p,Params)
nt=fn('get_n_tensors',I,P);name=fn('get_tensor_name',c.c_char_p,P,I)
size=fn('get_tensor_size',c.c_size_t,P,I);free=fn('free',None,P)
typ=fn('get_tensor_type',c.c_int,P,I)
for k in sys.argv[1:]:
    parts=collections.Counter(); layer=collections.Counter(); embedding=0
    for item in spec[k]:
        f=Path('models')/k/item['name']
        if not f.exists():break
        assert f.stat().st_size==item['size']
        ctx=load(bytes(f),Params(True,None));assert ctx
        for i in range(nt(ctx)):
            n=name(ctx,i).decode();s=size(ctx,i)
            if n.startswith('token_embd.'):embedding+=s;continue
            m=re.match(r'blk\.(\d+)\.',n)
            if not m:assert n.startswith(('output.','output_norm.')),n
            layer[int(m.group(1)) if m else 1000]+=s
            parts[typ(ctx,i)]+=s
        free(ctx)
    else:
        out=Path(os.environ['O'])/k
        out.mkdir(exist_ok=True,parents=True)
        a=dict(bytes_by_ggml_type=dict(parts),embedding_bytes=embedding,total_layer_bytes=sum(layer.values()),output_bytes=layer[1000],bytes_by_layer=dict(layer))
        (out/'weights.json').write_text(json.dumps(a,indent=2)+'\n')
        print(k,'MiB for all layers',round(sum(layer.values())/2**20,2),'last 26 including head',round(sum(v for i,v in layer.items() if len(layer)-26<=i)/2**20,1),dict(parts))
