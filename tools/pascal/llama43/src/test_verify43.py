"""One deliberate corruption at a time, never modify the original data."""
from verify43 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','edge','branches','first','repeat2','repeat3','smoke','micro','micro2','joint','split','long'):
        shutil.copytree(root/folder,dst/folder,ignore=shutil.ignore_patterns('linux-x64','src'))
    (dst/'src').mkdir()
    shutil.copyfile(root/'src/modern.json',dst/'src/modern.json')
    shutil.copyfile(root/"src/inventory39.json",dst/"src/inventory39.json")
    all_checks(dst)
    passed=[]
    def reject(where,mutate):
        file=dst/where
        orig=file.read_bytes()
        new=mutate(orig)
        assert orig!=new
        try:
            file.write_bytes(new)
            all_checks(dst)
        except (AssertionError,ValueError):
            passed.append(where)
        else:raise RuntimeError('Accepted tampering: '+where)
        finally:file.write_bytes(orig)
    def row(file,change):
        def patch(raw):
            rows=list(map(json.loads,raw.splitlines()))
            change(rows[0])
            return b''.join(json.dumps(r).encode()+b'\n' for r in rows)
        reject(file,patch)
    for field,v in [('text','changed'),('prompt_digest','0'*64),('depth',8120),('stage','audit'),('limit',31),('wall',0.001)]:
        row('raw/q4-p43-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('repeat2/raw/q4-p43-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('repeat2/raw/q4-stock-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('checks/q4-p43-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/q4-p43-chat-wide-clean.scores.json',scores)
    reject('repeat2/checks/q4-p43-chat-wide-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P40 restore prefix=8188',b'P40 restore prefix=8187',1))
    reject('branches/checks/runtime.txt',lambda b:b.replace(b'P40 restore prefix=8188 checked=1',b'P40 restore prefix=8188 checked=0',1))
    row('edge/raw/q4-p43-chat-fine.jsonl',lambda r:r.update(index=12))
    row('branches/raw/q4-p43-chat-branches.jsonl',lambda r:r.update(fresh=4))
    row('branches/checks/q4-p43-chat-branches.requests',lambda r:r.update(tokens=[]))
    reject('smoke/checks/api-q4-p43.json',lambda b:b.replace(b'401',b'403',1))
    reject('first/checks/q4-p43-chat-wide-firstscore-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P41 reuse pos=8188',b'P41 reuse pos=8187',1))
    reject('branches/checks/runtime.txt',lambda b:b.replace(b'P41 store pos=8188',b'P41 reuse pos=8188',1))
    reject('first/checks/runtime.txt',lambda b:b.replace(b'P41 saved=6',b'P41 saved=7',1))
    reject('micro/micro.csv',lambda b:b.rsplit(b'\n',2)[0]+b'\n')
    row('repeat3/raw/q4-p43-chat-wide-clean.jsonl',lambda r:r.update(text='changed'))
    reject("checks/runtime.txt",lambda b:b.replace(b"P42 depth=8192",b"P42 depth=7777",1))
    reject("checks/runtime.txt",lambda b:b.replace(b"copies=24 bytes=70778880",b"copies=23 bytes=70778880",1))
    reject("joint/joint.csv",lambda b:b.rsplit(b"\n",2)[0]+b"\n")
    reject("split/joint.csv",lambda b:b.rsplit(b"\n",2)[0]+b"\n")
    row("raw/q4-p43-chat-wide-clean.jsonl",lambda r:r["timings"].update(predicted_ms=1))
    row("long/raw/q4-p43-chat-wide-long-clean.jsonl",lambda r:r.update(text="changed"))
    reject("long/checks/q4-p43-chat-wide-long-clean.scores.json",scores)
    reject("checks/runtime.txt",lambda b:b.replace(b"P43 variant=431",b"P43 variant=411",1))
    reject("checks/runtime.txt",lambda b:b.replace(b"bytes=521472000",b"bytes=521472002",1))
    reject("joint/joint.csv",lambda b:b.replace(b",4128,24,",b",4128,23,",1))
    reject("micro2/micro.csv",lambda b:b.replace(b",248320,",b",248300,",1))
    print(len(passed),'negative tests passed')
