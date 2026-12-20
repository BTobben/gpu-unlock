"""Inject errors into disposable records to test precision, timings and API checks."""
import json,shutil,os,subprocess,sys,tempfile
from pathlib import Path
if not __debug__:raise SystemExit('Run tests with assertions')
o=Path(os.environ['O'])
with tempfile.TemporaryDirectory(prefix='verify22-') as name:
    root=Path(name)
    for d in ('driver','checks','raw','reference','src'):
        shutil.copytree(o/d,root/d)
    def run(fail=False):
        r=subprocess.run([sys.executable,root/'src/verify.py'],env=dict(os.environ,O=name),capture_output=True,text=True)
        if fail:
            assert r.returncode and 'AssertionError' in r.stderr,r.stderr
        elif r.returncode:raise ValueError(r.stderr)
    run()
    for model in ['q4','q9']:
        for field in ('score','hash','text','prompt','usage','depth','wall','timing','stream','prompt_time','cached','wall_nan'):
            tag=model+'-p22-chat'
            if field in ('score','hash'):
                p=root/f'checks/{tag}.trace.json'
            elif field=='stream':
                p=root/f'checks/api-{model}-p22.json'
            else:p=root/f'raw/{tag}-clean.jsonl'
            data=p.read_bytes()
            if field in ('score','hash','stream'):
                t=json.loads(data)
                if field=='score':t['requests'][-1]['sha256']='0'*64
                if field=='hash':t['sha256']='0'*64
                if field=='stream':t['stream_equal']=False
                p.write_text(json.dumps(t))
            else:
                rows=list(map(json.loads,data.splitlines()))
                r=rows[-1]
                if field=='text':r['text']+='x'
                if field=='usage':r['usage']['completion_tokens']+=1
                if field=='depth':r['depth']-=1
                if field=='wall':r['wall']=0.
                if field=='prompt_time':r['timings']['prompt_ms']+=10
                if field=='cached':r['timings']['cache_n']-=1
                if field=='wall_nan':r['wall']=float('nan')
                if field=='timing':r['timings']['predicted_ms']+=100
                if field=='prompt':r['prompt_digest']='0'*64
                p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
            run(True)
            p.write_bytes(data)
            print(model,field,'rejected')
    run()
    print('All restored datasets passed.')
