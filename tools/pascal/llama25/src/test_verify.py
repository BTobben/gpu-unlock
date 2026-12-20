"""Inject faults into temporary copies. Each fault must independently stop verification."""
from pathlib import Path
import tempfile,subprocess,sys,os,shutil,json
if not __debug__:raise SystemExit('Run tests with assertions')
o=Path(os.environ['O'])
with tempfile.TemporaryDirectory(prefix='verify25-') as name:
    root=Path(name)
    for d in ('driver','checks','raw','reference','src'):
        shutil.copytree(o/d,root/d)
    def run(fail=False):
        r=subprocess.run([sys.executable,root/'src/verify.py'],env=dict(os.environ,O=name),capture_output=True,text=True)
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
    for key in ('stock','p25','core'):
        base='q4-p25-chat-core' if key=='core' else 'q4-'+key+'-chat'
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
    reject('checks/api-q4-p25.json','stream',lambda x:x.update(stream_equal=False))
    reject('checks/api-q4-p25.json','auth',lambda x:x.update(unauthenticated=200))
    reject('checks/api-q4-p25.json','sampler',lambda x:x['checks'][1].update(text='x'))
    reject('checks/q4-p25-chat-boundary.trace.json','boundary',lambda x:x.update(identical=False))
    reject('raw/q4-p25-chat-core-boundary.jsonl','change',lambda x:x.update(offset=-1))
    reject('checks/api-q4-p25core.json','stream',lambda x:x.update(stream_equal=False))
    run()
    reject('checks/q2-p25-chat-wide.trace.json','2B scores',lambda x:x.update(identical=False))
    reject('raw/gemma-stock-chat-wide-sse-clean.jsonl','other model',lambda x:x.update(text=''))
    reject('checks/q4-p25-chat-wide.trace.json','4B extra scores',lambda x:x.update(identical=False))
    reject('raw/lfm3-stock-chat-wide-long-sse-clean.jsonl','long retrieval',lambda x:x.update(limit=16))
    p=root/'checks/runtime.txt'
    original=p.read_text()
    for before,after in [('P25 GDN split=3360','P25 GDN split=0'),('P25 mirror saved=2 hits=8','P25 mirror saved=2 hits=0'),('h64=16 h32=48','h64=16 h32=47'),('generation=2 common=32','generation=1 common=32')]:
        assert before in original
        p.write_text(original.replace(before,after,1))
        run(True)
        p.write_text(original)
        print(before,'corruption rejected')
    run()
    print('All restored datasets passed.')
