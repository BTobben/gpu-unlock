from measure import *
m=json.loads((src/'modern.json').read_text())
for tag in sys.argv[1:]:
    key=tag.split('-')[0]
    assert key in m
    path=Path('models/7B-Q40' if key=='q7' else 'weights')/m[key]['name']
    assert path.stat().st_size==m[key]['size']
    dst=o/'raw'/(tag+'.jsonl')
    if dst.exists():raise RuntimeError('existing results '+tag)
    Path(tag+'.requests').write_text('')
    run(tag,'cuda',[sys.executable,src/'modern.py',tag],dst,limit=66,minfree=6000)
    Path(tag+'.requests').replace(o/'checks'/(tag+'.requests'))
