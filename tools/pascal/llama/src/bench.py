from measure import *
modes={'neural':'neural','single':'single','duo':'single','trio':'neural'}
for tag in sys.argv[1:]:
    assert tag in ('stock','attention','direct') or tag in modes
    cfg={}
    if tag!='stock':cfg['PASCAL_ATT15']='1'
    if tag in modes:
        name=json.loads((src/'models.json').read_text())['draft13'][0]['name']
        path=Path('models/draft13',name).resolve(strict=True)
        cfg.update(PASCAL_DRAFT16=str(path),PASCAL_MODE16=modes[tag],MICRO14='1')
    run(tag,'cuda',[sys.executable,src/'httpbench.py',tag],o/'raw'/(tag+'.jsonl'),cfg,limit=66,minfree=6000)
