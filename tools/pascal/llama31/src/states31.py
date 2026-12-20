"""Re-read fresh phase 30 binary checkpoints and match the earlier dual audit."""
import os,hashlib,struct,json
from pathlib import Path
if not __debug__:raise SystemExit('Run Python without optimization')
o=Path(os.environ['O'])
for suffix in ('','-mix','-boundary'):
    expected=json.loads((o/f'reference/states30{suffix}.json').read_text())
    out=[]
    with open('q4-p30-chat'+suffix+'.f32.states','rb') as f:
        for record in expected:
            assert record['bytes']==52691548 and record['identical']
            data=f.read(record['bytes'])
            assert len(data)==record['bytes']
            h=struct.unpack_from('<7I',data)
            assert h==(0xaf143cd8,0,1,record['position']-1,0,0,32)
            digest=hashlib.sha256(data).hexdigest()
            assert digest==record['sha256']==record['candidate']
            out.append(dict(position=h[3]+1,bytes=len(data),sha256=digest))
        assert not f.read(1)
    (o/f'checks/states30{suffix}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(suffix or 'main',len(out),'reference states verified')
