from measure import *
for tag in sys.argv[1:]:
    assert tag in ('stock','q4only','attention','shared','combined')
    cfg={}
    if tag in ('shared','combined'):cfg['MICRO14']=str(Path('micro14.bin').resolve())
    if tag in ('attention','combined'):cfg['PASCAL_ATT15']='1'
    run(tag,'cuda',[sys.executable,src/'httpbench.py',tag],o/'raw'/(tag+'.jsonl'),cfg,limit=66,minfree=6000)
