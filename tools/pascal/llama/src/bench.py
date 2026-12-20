from measure import *
for tag in sys.argv[1:]:
    cfg={}
    if tag in ('fase12','fase13'):
        cfg.update(PASCAL_FUSE='1',PASCAL_HEAD='7',PASCAL_MULTI='1',PASCAL_PROFILE=str(o/'profile.txt'),PASCAL_REUSE=str(o/'reuse.txt'),PASCAL_KV12='mixed',PASCAL_ATTN12='focus',PASCAL_GATE='1')
        if tag=='fase13':cfg.update(PASCAL_MODE13='index',PASCAL_COLUMNS13='1')
    elif tag!='stock':
        cfg.update(PASCAL14=tag)
        if tag=='micro':cfg['MICRO14']=str(Path('micro14.bin').resolve())
    run(tag,'phase8' if tag in ('fase12','fase13') else 'cuda',[sys.executable,src/'httpbench.py',tag],o/'raw'/(tag+'.jsonl'),cfg,limit=66,minfree=6000)
