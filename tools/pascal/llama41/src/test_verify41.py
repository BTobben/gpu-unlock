"""One deliberate corruption at a time, never modify the original data."""
from verify41 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','edge','branches','first','repeat2','repeat3','smoke','micro','ablation'):
        shutil.copytree(root/folder,dst/folder,ignore=shutil.ignore_patterns('linux-x64','src'))
    (dst/'src').mkdir()
    shutil.copyfile(root/'src/modern.json',dst/'src/modern.json')
    for name in ("selection41.json","dispatch41.cuh","tiles41.json","tiles41plan.h"):shutil.copyfile(root/"src"/name,dst/"src"/name)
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
        row('raw/q4-p41-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('repeat2/raw/q4-p41-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('repeat2/raw/q4-stock-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('checks/q4-p41-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/q4-p41-chat-wide-clean.scores.json',scores)
    reject('repeat2/checks/q4-p41-chat-wide-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P40 restore prefix=8188',b'P40 restore prefix=8187',1))
    reject('branches/checks/runtime.txt',lambda b:b.replace(b'P40 restore prefix=8188 checked=1',b'P40 restore prefix=8188 checked=0',1))
    row('edge/raw/q4-p41-chat-fine.jsonl',lambda r:r.update(index=12))
    row('branches/raw/q4-p41-chat-branches.jsonl',lambda r:r.update(fresh=4))
    row('branches/checks/q4-p41-chat-branches.requests',lambda r:r.update(tokens=[]))
    reject('smoke/checks/api-q4-p41.json',lambda b:b.replace(b'401',b'403',1))
    reject('first/checks/q4-p41-chat-wide-firstscore-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P41 reuse pos=8188',b'P41 reuse pos=8187',1))
    reject('branches/checks/runtime.txt',lambda b:b.replace(b'P41 store pos=8188',b'P41 reuse pos=8188',1))
    reject('first/checks/runtime.txt',lambda b:b.replace(b'P41 saved=6',b'P41 saved=7',1))
    reject('src/dispatch41.cuh',lambda b:b+b' ')
    reject('src/tiles41plan.h',lambda b:b+b' ')
    reject('micro/micro.csv',lambda b:b.rsplit(b'\n',2)[0]+b'\n')
    reject('ablation/checks/runtime.txt',lambda b:b.replace(b'P41 tile ',b'skip ',1))
    row('repeat3/raw/q4-p41-chat-wide-clean.jsonl',lambda r:r.update(text='changed'))
    print(len(passed),'negative tests passed')
