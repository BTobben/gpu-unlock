"""One GGUF at a time, validate SHA-256 against pinned model metadata."""
import json,sys,subprocess,hashlib,shutil
from pathlib import Path
models=json.loads(Path(__file__).with_name('models.json').read_text())
key=sys.argv[1]
files=models[key]
target=Path('models')/key
target.mkdir(parents=True,exist_ok=True)
if sum(f['size'] for f in files)>8_200_000_000: raise RuntimeError('Unexpected model size')
# Re-hash if either file or the pinned manifest changes. Local cache only.
stamp=target/'.verified-v1'
def signature():
    out=[]
    for item in files:
        f=target/item['name']
        if not f.is_file() or f.is_symlink():return None
        a=f.stat()
        if a.st_size!=item['size']:return None
        out.append([item['sha256'],a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns])
    return out
before=signature()
if before and stamp.exists() and stamp.read_text()==json.dumps(before):
    print('GGUF unchanged since SHA-256 verification',flush=True)
    sys.exit(0)
for item in files:
    path=target/item['name']
    if not path.exists():
        part=path.with_suffix('.partial')
        if shutil.disk_usage('.').free<item['size']+5_000_000_000: raise RuntimeError('Disk space')
        subprocess.run(['curl','-fsSL','--retry','4','--retry-delay','2','--connect-timeout','20','-C','-','-o',part,'-w','%{size_download} bytes in %{time_total} s\n',item['url']], check=True)
        if part.stat().st_size!=item['size'] or hashlib.file_digest(part.open('rb'),'sha256').hexdigest()!=item['sha256']:
            raise RuntimeError('Invalid file '+str(part))
        part.rename(path)
    elif hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=item['sha256']:
        raise RuntimeError('Existing file does not match')
    print(path, 'verified',flush=True)

after=signature()
if not after or (before and after!=before):raise RuntimeError('Model changed during check')
stamp.write_text(json.dumps(after))
