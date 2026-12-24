"""One deliberate corruption at a time, never modify the original data."""
from verify44 import root,all_checks,read
import tempfile,shutil,json
from pathlib import Path
assert __debug__
with tempfile.TemporaryDirectory() as name:
    dst=Path(name)/'trial'
    for folder in ('raw','checks','driver','reference','trace','smoke','joint'):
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
        row('raw/q4-p44-chat-wide-clean.jsonl',lambda r:r.update({field:v}))
    row('raw/q4-p41-chat-wide-clean.jsonl',lambda r:r['timings'].update(cache_n=0))
    row('raw/q4-stock-chat-wide-clean.jsonl',lambda r:r['usage'].update(completion_tokens=0))
    row('raw/q4-p43-chat-wide-clean.jsonl',lambda r:r['timings'].update(predicted_per_second=61.1))
    row('checks/q4-p44-chat-wide-clean.requests',lambda r:r.update(digest='f'*64))
    def scores(b):
        v=json.loads(b)
        v[0]['sha256']='a'*64
        return json.dumps(v).encode()
    reject('checks/q4-p44-chat-wide-clean.scores.json',scores)
    for was,new in [(b'P44 variant=430',b'P44 variant=431'),(b'bytes=521472000',b'bytes=0'),
                    (b'33/33 layers',b'32/33 layers'),(b'P41 saved=6',b'P41 saved=5')]:
        reject('checks/runtime.txt',lambda b:b.replace(was,new,1))
    reject('smoke/checks/api-q4-p44.json',lambda b:b.replace(b'401',b'200'))
    reject('trace/checks/runtime.txt',lambda b:b.replace(b'diff=0 ',b'diff=1 ',1))
    reject('trace/checks/runtime.txt',lambda b:b.replace(b'rope=192',b'rope=0',1))
    def csv_change(name,field,value):
        import csv,io
        def change(b):
            rows=list(csv.DictReader(io.StringIO(b.decode())))
            rows[-1][field]=str(value)
            out=io.StringIO()
            w=csv.DictWriter(out,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
            return out.getvalue().encode()
        reject(name,change)
    for field,v in [('changed',1),('words',48),('first',0),('key','10/gdn')]:
        csv_change('trace/layers.csv',field,v)
    for field,v in [('different',1),('topdiff',1),('state_equal',0),('state_bytes',0),('ms','nan'),('rope_calls',0),('q4_calls',1),('q6_calls',1),('other_calls',1),('tokens',47)]:
        csv_change('joint/joint.csv',field,v)
    reject('driver/after.txt',lambda b:b.replace(b'GeForce GTX 1070',b'GeForce GTX 1080',1))
    csv_change('driver/sensors.csv','temp_C',81)
    csv_change('driver/sensors.csv','free_MiB',139)
    csv_change('trace/driver/conditions.csv','thermal_us',-1)
    csv_change('joint/driver/sensors.csv','s',0)
    csv_change('smoke/driver/sensors.csv','free_MiB',0)
    print(len(passed),'beschadigde kopieën geweigerd')
