"""One deliberate corruption at a time, never modify the original data."""
from verify38 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','edge','extra','repeat2','micro','att','smoke'):
        shutil.copytree(root/folder,dst/folder,ignore=shutil.ignore_patterns('linux-x64','src'))
    (dst/'src').mkdir()
    shutil.copyfile(root/'src/modern.json',dst/'src/modern.json')
    for file in ('selection37.json','selection38.json','dispatch38.cuh','inventory38.json','attplan38.json','attplan38.cuh'):shutil.copyfile(root/'src'/file,dst/'src'/file)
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
        row('raw/q4-p38-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('repeat2/raw/q7-mat38-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('repeat2/raw/q4-stock-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('checks/q4-p38-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/q7-mat38-chat-wide-clean.scores.json',scores)
    reject('repeat2/checks/q4-p38-chat-wide-clean.scores.json',scores)
    reject('driver/q4-p38-chat-wide-clean.windows',lambda b:b.split(b'\n',1)[1])
    reject('driver/sensors.csv',lambda b:b.replace(b'q4-stock-chat-wide-clean',b'unrecognized',1))
    reject('checks/runtime.txt',lambda b:b.replace(b'P37 variant=',b'XX tensors=',1))
    row('edge/raw/q4-p38-chat-fine.jsonl',lambda r:r.update(offset=99))
    row('edge/raw/q7-p38-chat-fine.jsonl',lambda r:r.update(cache=r['depth']))
    reject('checks/q9-mat38-chat-wide-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P38 direct=',b'XX tensors=',1))
    row('edge/raw/q9-p38-chat-fine.jsonl',lambda r:r.update(new=r['old']))
    row('raw/q7-mat38-chat-wide-clean.jsonl',lambda r:r.update(text='unexpected'))
    reject('src/inventory38.json',lambda b:b.replace(b'2560 8192',b'2560 8193',1))
    reject('edge/checks/q7.json',lambda b:b.replace(b'"identical": true',b'"identical": false'))
    reject('checks/q9-p38-chat-wide-clean.scores.json',scores)
    row('edge/raw/q7-p38-chat-fine.jsonl',lambda r:r.update(new=r['old']))
    row('raw/q4-lean37-chat-wide-clean.jsonl',lambda r:r.update(text='unexpected'))
    reject('checks/runtime.txt',lambda b:b.replace(b'P38 depth=',b'XX depth=',1))
    reject('src/attplan38.cuh',lambda b:b.replace(b'128',b'127',1))
    reject('src/dispatch38.cuh',lambda b:b.replace(b'q9',b'qX',1))
    def warm(b):
        v=json.loads(b)
        v['warm']['text']='changed'
        return json.dumps(v).encode()
    reject('smoke/checks/api-q7-p38.json',warm)
    reject('smoke/checks/api-q9-mat38.json',warm)
    row('extra/raw/q9-mat38-chat-fine.jsonl',lambda r:r.update(new=r['old']))
    reject('att/micro.csv',lambda b:b.rsplit(b'\n',2)[0]+b'\n')
    reject('micro/micro.csv',lambda b:b.rsplit(b'\n',2)[0]+b'\n')
    reject('smoke/checks/api-q4-p38.json',lambda b:b.replace(b'401',b'200',1))
    all_checks(dst)
    print(len(passed),'corruptions rejected. Original trial verified.')
