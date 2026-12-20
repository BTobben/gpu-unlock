"""Negative controls. Modify only a private copy and require an audit failure."""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

if not __debug__:
    sys.exit('Run this test without Python optimization')
source = Path(os.environ['O']).resolve()
scripts = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(prefix='audit19-') as tmp:
    work = Path(tmp)
    for folder in ('raw', 'checks', 'linux-x64', 'integrity', 'driver'):
        shutil.copytree(source/folder, work/folder)
    shutil.copyfile(source/'summary.json', work/'summary.json')

    def check(script, expect_failure=False):
        result = subprocess.run([sys.executable, scripts/script], env=dict(os.environ, O=tmp),
                                text=True, capture_output=True)
        if expect_failure:
            if result.returncode == 0 or 'AssertionError' not in result.stderr:
                raise RuntimeError('Expected integrity rejection: '+result.stderr)
        elif result.returncode:
            raise RuntimeError(result.stderr)

    check('controle.py')
    check('integrity.py')
    cases = [('checks/hybrid.trace.json', 'controle.py', 'score'),
             ('raw/hybrid.jsonl', 'controle.py', 'token'),
             ('raw/select.jsonl', 'controle.py', 'answer'),
             ('integrity/replay.jsonl', 'integrity.py', 'prompt')]
    for filename, script, change in cases:
        path = work/filename
        original = path.read_bytes()
        if change == 'score':
            trace = json.loads(original)
            trace['requests'][3]['sha256'] = '0'*64
            path.write_text(json.dumps(trace))
        else:
            rows = list(map(json.loads, original.splitlines()))
            if change == 'answer':
                next(row for row in rows if 'expected' in row)['text'] += 'x'
            elif change == 'token':
                next(row for row in rows if 'ids' in row)['ids'][0] ^= 1
            else:
                rows[0]['prompt_digest'] = '0'*64
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        check(script, expect_failure=True)
        path.write_bytes(original)
        check(script)
        print('Rejected changed', change)
