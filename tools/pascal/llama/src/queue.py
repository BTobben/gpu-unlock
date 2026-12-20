"""Manage sequential test sets. Remove only the pinned downloads of verified completed runs."""
import os,sys,subprocess as sp,json,hashlib,csv,shutil
from pathlib import Path
src=Path(__file__).resolve().parent
models=json.loads((src/'models.json').read_text())
out=Path(os.environ['O'])
def fetch(k):
    files=models[k]
    dest=Path('models')/k
    held=sum(x.stat().st_size for x in Path('models').rglob('*') if x.is_file()) if Path('models').exists() else 0
    add=sum(item['size'] for item in files if not (dest/item['name']).exists())
    assert held+add < 35_000_000_000 and shutil.disk_usage('.').free>add+5_000_000_000
    if not all((dest/i['name']).exists() for i in files):
        sp.run([sys.executable,src/'fetch.py',k],check=True)
    for i in files:
        p=dest/i['name']
        assert p.stat().st_size==i['size'] and not p.is_symlink()
        with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
def clear(k):
    d=out/k
    for m in ['stock','phase4','phase5']:
        assert (d/(m+'-quality.csv')).read_bytes()==(d/'stock-quality.csv').read_bytes()
        assert len((d/'stock-quality.csv').read_text().splitlines())==49
        for test in (['tg64','tg128','d2048','d4096','kv4096'] if k in ['7B-Q4','7B-Q5'] else ['tg64']):
            assert json.loads((d/(test+'-1-'+m+'.json')).read_text())[0]['avg_ts']>0
    for i in models[k]:
        p=Path('models')/k/i['name']
        if not p.exists():continue
        assert not p.is_symlink() and p.stat().st_size==i['size'] and p.resolve().parent==Path.cwd()/'models'/k
        p.unlink()
        print('Removed',p,flush=True)
if __name__=='__main__':
    for k in sys.argv[2:]:
        assert k in models
        if sys.argv[1]=='fetch':fetch(k)
        elif sys.argv[1]=='clear': clear(k)
        else:raise SystemExit(2)
