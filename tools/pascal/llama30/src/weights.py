"""Pin public GGUF and verify complete downloads before starting a server."""
from pathlib import Path
import sys,subprocess,json,hashlib,shutil
m=json.loads(Path(__file__).with_name('modern.json').read_text())
d=Path('weights')
d.mkdir(exist_ok=True)
for k in sys.argv[1:]:
    f=m[k]
    dest=d/f['name']
    tmp=dest if dest.exists() else dest.with_suffix('.partial')
    if not dest.exists():
        if shutil.disk_usage(d).free < f['size']+8_000_000_000:raise SystemExit('Insufficient free space')
        url='https://huggingface.co/'+f['repo']+'/resolve/'+f['revision']+'/'+f['name']
        subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','-C','-','-o',tmp,'-w','%{size_download} bytes in %{time_total} s\n',url],check=True)
    with tmp.open('rb') as src:
        if tmp.stat().st_size!=f['size'] or hashlib.file_digest(src,'sha256').hexdigest()!=f['sha256']:raise SystemExit('GGUF hash failure')
    if tmp!=dest:tmp.rename(dest)
    print(k,'ok',flush=True)
