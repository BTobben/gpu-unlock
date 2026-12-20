"""Compare complete serialized b13525 recurrent states, including all headers."""
import hashlib,struct,json,os,sys
from pathlib import Path
if not __debug__:raise SystemExit('Assertions required')
o=Path(os.environ['O'])
size=52691548
def compare(suffix):
    old=Path('q4-p29-chat'+suffix+'.f32.states')
    new=Path('q4-p30-chat'+suffix+'.f32.states')
    rows=[]
    with old.open('rb') as ref,new.open('rb') as f:
        while True:
            a,b=ref.read(size),f.read(size)
            if not a and not b:break
            assert len(a)==len(b)==size
            h=struct.unpack_from('<7I',a)
            assert h[:3]==(0xaf143cd8,0,1) and h[4:]==(0,0,32)
            pos=h[3]+1
            if a!=b:
                at=next(i for i in range(size) if a[i]!=b[i])
                raise AssertionError((suffix,len(rows),pos,'first byte mismatch',at))
            rows.append(dict(position=pos,bytes=size,sha256=hashlib.sha256(a).hexdigest(),
                             candidate=hashlib.sha256(b).hexdigest(),identical=True))
    assert len(rows)==(10 if suffix=='-boundary' else 4),len(rows)
    (o/'checks'/('states'+suffix+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
    print(suffix,len(rows),'complete snapshots equal',flush=True)
for which in sys.argv[1:]:compare({'main':'','mix':'-mix','boundary':'-boundary'}[which])
