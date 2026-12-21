"""Inject faults into temporary copies. Each fault must independently stop verification."""
from pathlib import Path
import tempfile,subprocess,sys,os,shutil,json
if not __debug__:raise SystemExit('Run tests with assertions')
o=Path(os.environ['O'])
with tempfile.TemporaryDirectory(prefix='verify33-') as name:
    root=Path(name)
    for d in ('driver','checks','raw','reference','src','wide','extra','repeat'):
        shutil.copytree(o/d,root/d)
    def run(fail=False):
        r=subprocess.run([sys.executable,root/'src/verify.py'],env=dict(os.environ,O=str(root)),capture_output=True,text=True)
        if fail:
            assert r.returncode and 'AssertionError' in r.stderr,r.stderr
        elif r.returncode:raise ValueError(r.stderr)
    run()
    def reject(file,field,mutate):
        p=root/file
        initial=p.read_bytes()
        many=p.suffix=='.jsonl'
        obj=list(map(json.loads,initial.splitlines())) if many else json.loads(initial)
        mutate(obj[-1] if many else obj)
        p.write_text(''.join(json.dumps(x)+'\n'for x in obj) if many else json.dumps(obj))
        run(True)
        p.write_bytes(initial)
        print(file,field,'rejected')
    for key in ('stock','p32','p33'):
        base='q4-'+key+'-chat'
        t='checks/'+base+'.trace.json'
        reject(t,'score',lambda v:v['requests'][-1].update(sha256='0'*64))
        reject(t,'hash',lambda v:v.update(sha256='0'*64))
        reject(t,'finite',lambda v:v.update(finite=False))
        reject(t,'rows',lambda v:v.update(equal_rows=991))
        for field,mutation in {
            'text':lambda r:r.update(text=r['text']+'x'),
            'usage':lambda r:r['usage'].update(completion_tokens=0),
            'depth':lambda r:r.update(depth=1),
            'duration':lambda r:r.update(wall=0.),
            'invalid':lambda r:r.update(wall=float('nan')),
            'decode':lambda r:r['timings'].update(predicted_ms=77),
            'prompt':lambda r:r.update(prompt_digest='0'*64),
            'input_time':lambda r:r['timings'].update(prompt_ms=1),
            'cache':lambda r:r['timings'].update(cache_n=0),
            'early':lambda r:r['deltas'].__setitem__(0,0.001),
            'late':lambda r:r['deltas'].__setitem__(-1,r['wall']+1),
            'out_of_order':lambda r:r['deltas'].reverse(),
            'no_content':lambda r:r.update(deltas=[]),
        }.items():
            reject('raw/'+base+'-sse-clean.jsonl',field,mutation)
        reject('raw/'+base+'-repeat-sse-clean.jsonl','repeat',lambda r:r.update(text=''))
        reject('raw/'+base+'-mix-sse-clean.jsonl','mixed limit',lambda r:r.update(limit=99))
        reject('checks/'+base+'-mix.trace.json','mixed score',lambda v:v.update(identical=False))
    reject('checks/api-q4-p33.json','stream',lambda x:x.update(stream_equal=False))
    reject('checks/api-q4-p33.json','auth',lambda x:x.update(unauthenticated=200))
    reject('checks/api-q4-p33.json','sampler',lambda x:x['checks'][1].update(text='x'))
    reject('checks/q4-p33-chat-boundary.trace.json','boundary',lambda x:x.update(identical=False))
    reject('raw/q4-p33-chat-boundary.jsonl','change',lambda x:x.update(offset=-1))
    reject('checks/api-q4-stock.json','auth',lambda x:x.update(unauthenticated=200))
    reject('checks/api-q4-stock.json','stream',lambda x:x.update(stream_equal=False))
    reject('checks/q4-p33-chat-fine.trace.json','fine score',lambda v:v.update(identical=False))
    reject('raw/q4-p33-chat-fine.jsonl','fine state',lambda v:v.update(cache=0))
    p=root/'checks/runtime.txt'
    original=p.read_text()
    for before,after in [('P33 prepared=','P33 prepared=-'),('P33 full=','P33 full=-'),('P31 loads=','P31 loads=-'),('P31 published base=','P31 published base=-'),
                         ('P31 snapshots=','P31 snapshots=-'),('P31 n=','P31 n=-'),
                         (' gpu=1 refresh=',' gpu=0 refresh='),('P31 base=8064 shared=53','P31 base=8064 shared=0'),(' skips=0',' skips=1'),('P32 depth=','P32 depth=-'),(' verified=',' verified=-'),(' splits=15',' splits=16'),
                         ('conv=24 state=24 ready=1','conv=24 state=23 ready=1'),('P29 packed=','P29 packed=-'),
                         (' four=',' four=-'),('P28 tiles ref=0','P28 tiles ref=1'),
                         ('shared=33 skip=32','shared=31 skip=32'),('skip=64','skip=0'),('P27 attention hits=','P27 attention hits=1'),
                         (' floats=',' floats=1'),('P25 GDN split=','P25 GDN split=-')]:
        assert before in original
        p.write_text(original.replace(before,after,1))
        run(True)
        p.write_text(original)
        print(before,'corruption rejected')
    run()
    reject('wide/checks/q2.json','wide result',lambda v:v.update(identical=False))
    reject('wide/raw/gemma-portable-chat-wide-clean.jsonl','wide content',lambda r:r.update(text='bad'))
    reject('raw/q4-p33-chat-nopack-mix-sse-clean.jsonl','control',lambda r:r.update(wall=0))
    run()
    reject('extra/checks/q4-p33.json','score replay',lambda v:v['checks'][0].update(sha256='0'*64))
    reject('extra/raw/q4-p32-chat-wide-clean.jsonl','cached count',lambda r:r['usage']['prompt_tokens_details'].update(cached_tokens=0))
    reject('repeat/raw/q4-p33-chat-sse-clean.jsonl','repeat timing',lambda r:r.update(wall=r['wall']+0.5))
    reject('repeat/extra/checks/q4-p32.json','repeat score',lambda v:v['checks'][0].update(sha256='0'*64))
    print('All restored datasets passed.')
