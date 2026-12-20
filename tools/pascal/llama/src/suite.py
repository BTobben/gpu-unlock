from measure import *
m=json.loads((src/'modern.json').read_text())
for tag in sys.argv[1:]:
    key=tag.split('-')[0]
    assert key in m
    path=Path('weights')/m[key]['name']
    if path.stat().st_size!=m[key]['size']:raise RuntimeError('missing GGUF')
    run(tag,'cuda',[sys.executable,src/'modern.py',tag],o/'modern'/(tag+'.jsonl'),limit=66,minfree=6000)
