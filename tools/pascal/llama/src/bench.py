from measure import *
modes={'pick':'single','replay':'single','select':'select','hybrid':'hybrid'}
for name_run in sys.argv[1:]:
    extra=name_run.endswith('-test')
    tag=name_run.removesuffix('-test')
    assert tag=='stock' or tag in modes
    cfg={}
    if tag in modes:
        name=json.loads((src/'models.json').read_text())['draft13'][0]['name']
        path=Path('models/draft13',name).resolve(strict=True)
        cfg.update(PASCAL_DRAFT16=str(path),PASCAL_MODE16=modes[tag],MICRO14='1',PASCAL_ATT15='1')
        if tag!='select':cfg['PASCAL_PICK18']='1'
        if tag=='replay':cfg['PASCAL_REPLAY19']='1'
    run(name_run,'cuda',[sys.executable,src/'httpbench.py',name_run],o/('integrity' if extra else 'raw')/(tag+'.jsonl'),cfg,limit=66,minfree=6000)
