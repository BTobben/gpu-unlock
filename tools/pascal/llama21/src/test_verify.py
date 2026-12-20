"""Fault injection in private copies of manifest records. No GPU required."""
import json,shutil,os,subprocess,sys,tempfile
from pathlib import Path
if not __debug__:raise SystemExit('Run tests with assertions')
o=Path(os.environ['O'])
with tempfile.TemporaryDirectory(prefix='verify21-') as name:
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
        for field in ('score','hash','token','prompt','text','time'):
            fn=f'checks/{model}-new.trace.json' if field in ('score','hash') else f'raw/{model}-new-clean.jsonl'
            p=root/fn
            data=p.read_bytes()
            if field in ('score','hash'):
                t=json.loads(data)
                if field=='score':t['requests'][-1]['sha256']='0'*64
                else:t['sha256']='0'*64
                p.write_text(json.dumps(t))
            else:
                rows=list(map(json.loads,data.splitlines()))
                if field=='token':rows[0]['ids'][0]^=1
                if field=='prompt':rows[2]['prompt_digest']='0'*64
                if field=='text':rows[-1]['text']+='x'
                if field=='time':rows[0]['timings']['predicted_ms']+=100
                p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            run(True)
            p.write_bytes(data)
            print(model,field,'rejected')
    run()

    for field in ('text','usage','depth','wall','prompt'):
        p=root/'raw/q4-new-chat-clean.jsonl'
        data=p.read_bytes()
        rows=list(map(json.loads,data.splitlines()))
        r=rows[-1]
        if field=='text':r['text']+='x'
        if field=='usage':r['usage']['completion_tokens']+=1
        if field=='depth':r['depth']-=1
        if field=='wall':r['wall']=0.
        if field=='prompt':r['prompt_digest']='0'*64
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        run(True)
        p.write_bytes(data)
        print('chat',field,'rejected')
    run()
    print('All restored datasets passed.')
