"""One deliberate corruption at a time, never modify the original data."""
from verify34 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','edge','ablation','transfer','smoke'):
        shutil.copytree(root/folder,dst/folder,ignore=shutil.ignore_patterns('linux-x64','src'))
    (dst/'src').mkdir()
    shutil.copyfile(root/'src/modern.json',dst/'src/modern.json')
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
        row('raw/k4-p34-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('raw/smol3-p34-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('raw/llama1-portable-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('checks/llama1-p34-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/q2-p34-chat-wide-clean.scores.json',scores)
    reject('ablation/checks/k4-nomat-chat-wide-clean.scores.json',scores)
    reject('driver/gemma-p34-chat-wide-clean.windows',lambda b:b.split(b'\n',1)[1])
    reject('driver/sensors.csv',lambda b:b.replace(b'q4-stock-chat-wide-clean',b'unrecognized',1))
    reject('checks/runtime.txt',lambda b:b.replace(b'offloaded ',b'not loaded ',1))
    row('edge/raw/q9-p34-chat-fine.jsonl',lambda r:r.update(offset=99))
    row('edge/raw/q2-p34-chat-fine.jsonl',lambda r:r.update(cache=r['depth']))
    row('transfer/raw/gemma-p34-chat-fine.jsonl',lambda r:r.update(tokens=[-1]))
    reject('smoke/checks/api-llama1-p34.json',lambda b:b.replace(b'401',b'200',1))
    all_checks(dst)
    print(len(passed),'corruptions rejected. Original trial verified.')
