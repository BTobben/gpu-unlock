"""One deliberate corruption at a time, never modify the original data."""
from verify37 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','edge','repeat2','micro','smoke'):
        shutil.copytree(root/folder,dst/folder,ignore=shutil.ignore_patterns('linux-x64','src'))
    (dst/'src').mkdir()
    shutil.copyfile(root/'src/modern.json',dst/'src/modern.json')
    for file in ('selection36.json','dispatch37.cuh','selection37.json','inventory36.json'):shutil.copyfile(root/'src'/file,dst/'src'/file)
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
        row('raw/k4-p37-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('repeat2/raw/k5-p36-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('repeat2/raw/k4-stock-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('checks/k4-p36-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/k5-p36-chat-wide-clean.scores.json',scores)
    reject('repeat2/checks/k4-p37-chat-wide-clean.scores.json',scores)
    reject('driver/k4-p36-chat-wide-clean.windows',lambda b:b.split(b'\n',1)[1])
    reject('driver/sensors.csv',lambda b:b.replace(b'k4-stock-chat-wide-clean',b'unrecognized',1))
    reject('checks/runtime.txt',lambda b:b.replace(b'P37 variant=',b'XX tensors=',1))
    row('edge/raw/k4-p37-chat-fine.jsonl',lambda r:r.update(offset=99))
    row('edge/raw/k5-p37-chat-fine.jsonl',lambda r:r.update(cache=r['depth']))
    reject('checks/q25-p36-chat-wide-clean.scores.json',scores)
    reject('checks/runtime.txt',lambda b:b.replace(b'P36 tensors=',b'XX tensors=',1))
    row('edge/raw/lfm3-p37-chat-fine.jsonl',lambda r:r.update(new=r['old']))
    row('raw/q08-p36-chat-wide-clean.jsonl',lambda r:r.update(text='unexpected'))
    reject('src/inventory36.json',lambda b:b.replace(b'2048 8192',b'2048 8193',1))
    reject('edge/checks/q08.json',lambda b:b.replace(b'"identical": true',b'"identical": false'))
    reject('checks/q9-p37-chat-wide-clean.scores.json',scores)
    row('edge/raw/q7-p37-chat-fine.jsonl',lambda r:r.update(new=r['old']))
    row('raw/q4-lean37-chat-wide-clean.jsonl',lambda r:r.update(text='unexpected'))
    reject('src/dispatch37.cuh',lambda b:b.replace(b'q9',b'qX',1))
    def warm(b):
        v=json.loads(b)
        v['warm']['text']='changed'
        return json.dumps(v).encode()
    reject('smoke/checks/api-q7-p37.json',warm)
    reject('micro/micro.csv',lambda b:b.rsplit(b'\n',2)[0]+b'\n')
    reject('smoke/checks/api-k4-p37.json',lambda b:b.replace(b'401',b'200',1))
    all_checks(dst)
    print(len(passed),'corruptions rejected. Original trial verified.')
