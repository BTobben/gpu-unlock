"""Fault injection in private copies of manifest records. No GPU required."""
import json,shutil,os,subprocess,sys,tempfile
from pathlib import Path
if not __debug__:raise SystemExit('Run tests with assertions')
o=Path(os.environ['O'])
with tempfile.TemporaryDirectory(prefix='verify20-') as name:
    root=Path(name)
    for d in ('driver','checks','raw','reference19','src'):
        shutil.copytree(o/d,root/d)
    def run(fail=False):
        r=subprocess.run([sys.executable,root/'src/verify.py'],env=dict(os.environ,O=name),capture_output=True,text=True)
        if fail:
            assert r.returncode and 'AssertionError' in r.stderr,r.stderr
        elif r.returncode:raise ValueError(r.stderr)
    run()
    for model in ['q4','gemma']:
        for field in ('score','hash','token','prompt','text','time'):
            fn=f'checks/{model}-pack.trace.json' if field in ('score','hash') else f'raw/{model}-pack-clean.jsonl'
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
    print('Both restored datasets passed.')
