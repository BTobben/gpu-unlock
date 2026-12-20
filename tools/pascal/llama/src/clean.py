"""Remove only the verified download paths after all validation steps are complete."""
from pathlib import Path
import os,json,sys
k=sys.argv[1]
d=Path(os.environ['O'])/k
assert len(list(d.glob('tg64-*.json')))==18 and len(list(d.glob('tg128-*.json')))==8
assert (d/'text-stock.txt').read_bytes()==(d/'text-phase4.txt').read_bytes()
assert (d/'validate-quality.csv').read_bytes()==(d/'reference.csv').read_bytes()
assert (d/'summary.csv').is_file()
for item in json.loads(Path(__file__).with_name('models.json').read_text())[k]:
    p=Path('models')/k/item['name']
    if not p.exists():continue
    assert not p.is_symlink() and p.stat().st_size==item['size']
    p.unlink()
    print('Removed',p)
