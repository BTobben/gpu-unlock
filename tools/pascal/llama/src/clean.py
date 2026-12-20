"""Remove only the verified checkpoint files after checking the matching measurements."""
from pathlib import Path
import json,sys,os
root=Path(os.environ['O'])
key=sys.argv[1]
out=root/key
models=json.loads(Path(__file__).with_name('models.json').read_text())
items=models[key]
assert (out/'quality-stock.csv').read_bytes()==(out/'quality-pascal.csv').read_bytes()
assert len((out/'quality-stock.csv').read_text().splitlines())==49
for i in range(1,5):
    for mode in ('stock','pascal'):
        data=json.loads((out/f'{i}-{mode}.json').read_text())
        assert len(data)==2 and all(r['backends']=='CUDA' and len(r['samples_ts'])==(1 if key.startswith('7B') else 2) and Path(r['model_filename']).name==items[0]['name'] for r in data)
for item in items:
    f=Path('models')/key/item['name']
    if f.exists():
        assert not f.is_symlink() and f.stat().st_size==item['size']
        f.unlink()
        print('Removed benchmark copy',f)
