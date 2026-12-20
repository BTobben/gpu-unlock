from measure import *
for tag in sys.argv[1:]:
    cfg={'PASCAL_FUSE':'1','PASCAL_HEAD':'7','PASCAL_MULTI':'1','PASCAL_PROFILE':str(o/'profile.txt'),'PASCAL_REUSE':str(o/'reuse.txt')}
    if tag.startswith('fase12'):
        cfg['PASCAL_KV12']='full' if 'fp16' in tag else 'mixed'
        cfg['PASCAL_ATTN12']='full' if 'dense' in tag else ('fast' if 'fast' in tag else 'focus' if 'focus' in tag else 'balanced')
        if 'ungated' not in tag:cfg['PASCAL_GATE']='1'
    stock=tag.startswith('stock')
    run(tag,'cuda' if stock else 'phase8',[sys.executable,src/'httpbench.py',tag],o/('repeat' if tag.endswith('-repeat') else 'raw')/(tag+'.jsonl'),{} if stock else cfg,limit=66,minfree=6000)
