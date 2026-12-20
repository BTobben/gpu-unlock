from measure import *
modes=('neural','single','adaptive')
for tag in sys.argv[1:]:
    assert tag in ('stock','attention','combined')+modes
    cfg={}
    if tag=='combined':cfg['MICRO14']=str(Path('micro14.bin').resolve())
    if tag!='stock':cfg['PASCAL_ATT15']='1'
    if tag in modes:
        model=src/'models.json'
        name=json.loads(model.read_text())['draft13'][0]['name']
        path=Path('models/draft13',name).resolve(strict=True)
        cfg.update(PASCAL_DRAFT16=str(path),PASCAL_MODE16=tag,MICRO14='1')
    run(tag,'cuda',[sys.executable,src/'httpbench.py',tag],o/'raw'/(tag+'.jsonl'),cfg,limit=66,minfree=6000)
