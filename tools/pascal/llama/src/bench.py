from measure import *
for tag in sys.argv[1:]:
    cfg=dict(PASCAL_FUSE='1',PASCAL_HEAD='7',PASCAL_MULTI='1',PASCAL_PROFILE=str(o/'profile.txt'),PASCAL_REUSE=str(o/'reuse.txt'),PASCAL_KV12='mixed',PASCAL_ATTN12='focus',PASCAL_GATE='1')
    stock=tag.startswith('stock')
    if tag.startswith('fase13'):
        if tag.split('-')[1] in ('joint','duo','trio','mono','index','packed','reuse'):cfg['PASCAL_COLUMNS13']='1'
        if 'packed' in tag:cfg['PASCAL_PACK13']='1'
        if 'index' not in tag and 'reuse' not in tag:
            cfg['PASCAL_DRAFT13']=str(next(Path('models/draft13').glob('*.gguf')))
        cfg['PASCAL_MODE13']=tag.split('-')[1]
    run(tag,'cuda' if stock else 'phase8',[sys.executable,src/'httpbench.py',tag],o/('repeat' if tag.endswith('-repeat') else 'raw')/(tag+'.jsonl'),{} if stock else cfg,limit=66,minfree=6000)
