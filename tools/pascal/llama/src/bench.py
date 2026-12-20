from measure import *
modes={'duo':'single','trio':'neural','base':'single','fast':'single','pair':'neural','pick':'single'}
for run_id in sys.argv[1:]:
    tag='fast' if run_id=='recheck' else run_id
    assert tag in ('stock','direct','plain') or tag in modes
    cfg={}
    if tag!='stock':cfg['PASCAL_ATT15']='1'
    if tag in modes:
        name=json.loads((src/'models.json').read_text())['draft13'][0]['name']
        path=Path('models/draft13',name).resolve(strict=True)
        cfg.update(PASCAL_DRAFT16=str(path),PASCAL_MODE16=modes[tag],MICRO14='1')
        if tag in ('fast','pair','pick'):cfg['PASCAL_PICK18']='1'
        if tag in ('fast','pair'):cfg['PASCAL_SMALL18']='1'
    run(run_id,'cuda',[sys.executable,src/'httpbench.py',run_id],o/('checks' if run_id=='recheck' else 'raw')/(run_id+'.jsonl'),cfg,limit=66,minfree=6000)
