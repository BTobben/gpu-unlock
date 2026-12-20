"""One GGUF at a time, validate SHA-256 against pinned model metadata."""
import json,sys,subprocess,hashlib,shutil
from pathlib import Path
models=json.loads(Path(__file__).with_name('models.json').read_text())
key=sys.argv[1]
files=models[key]
target=Path('models')/key
target.mkdir(parents=True,exist_ok=True)
if sum(f['size'] for f in files)>6_000_000_000: raise RuntimeError('Unexpected model size')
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
