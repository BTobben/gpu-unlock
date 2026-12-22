"""Read the block matrix inventory from hash-checked GGUF v3 files, without loading weights."""
import json,struct
from pathlib import Path
from collections import Counter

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
            if name.startswith('blk.') and len(dims)==2:
                width,rows=dims
                shapes[f'{t} {width} {rows}']+=1
        return dict(sorted(shapes.items()))


if __name__=='__main__':
    models=json.loads(Path(__file__).with_name('modern.json').read_text())
    def read(k):
        parts=sorted(Path('models/7B-Q40').glob('qwen2.5-7b-*.gguf')) if k=='q7' else [Path('weights')/models[k]['name']]
        result=Counter()
        for file in parts:result.update(inventory(file))
        return dict(sorted(result.items()))
    print(json.dumps({k:read(k) for k in ('q4','q7','q9')},indent=2))
