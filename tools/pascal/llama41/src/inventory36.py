"""Read the K-matrix inventory from hash-checked GGUF v3 files, without loading weights."""
import json,struct
from pathlib import Path
from collections import Counter
from profile36 import KEYS
from selection36 import modes

def inventory(path):
    with path.open('rb') as f:
        def number(fmt='Q'):
            return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
        def skip(t):
            if t==8:
                f.seek(number(),1)
            elif t==9:
                element=number('I')
                for _ in range(number()):skip(element)
            else:
                f.seek((1,1,2,2,4,4,4,1,0,0,8,8,8)[t],1)
        assert f.read(4)==b'GGUF' and number('I')==3
        count,kv=number(),number()
        for _ in range(kv):
            skip(8)
            skip(number('I'))
        shapes=Counter()
        for _ in range(count):
            name=f.read(number()).decode()
            dims=tuple(number() for _ in range(number('I')))
            t=number('I')
            number() # offset relative to the tensor data
            if name.startswith('blk.') and t in (12,13):
                width,rows=dims
                shapes[f'Q{t-8}_K {width} {rows}']+=1
        return dict(sorted(shapes.items()))

def expected(shapes,plan,profile):
    tensors=direct=mem=elements=0
    for shape,count in shapes.items():
        kind,width,rows=shape.split()
        assert kind in ('Q4_K','Q5_K') and int(width)%256==0 and count>0
        if shape not in plan:
            assert shape=='Q4_K 2048 16' # narrow LFM3 projections
            continue
        name=plan[shape]['p36' if profile=='p36' else 'port']
        if name=='native':continue
        stride=next(b for prefix,b in modes.items() if name.startswith(prefix))
        if stride==-1:stride=148 if kind=='Q4_K' else 180
        if stride==0:direct+=count
        tensors+=count
        elements+=count*int(rows)
        mem+=count*(int(width)//256)*int(rows)*stride
    return dict(tensors=tensors,direct=direct,bytes=mem,floats=elements)

if __name__=='__main__':
    src=Path(__file__).parent
    models=json.loads((src/'modern.json').read_text())
    print(json.dumps({k:inventory(Path('weights')/models[k]['name']) for k in KEYS},indent=2))
