from measure import *
for tag in sys.argv[1:]:
    cfg={'PASCAL_FUSE':'1','PASCAL_HEAD':'7','PASCAL_MULTI':'1','PASCAL_PROFILE':str(o/'profile.txt')}
    if tag.startswith('fase11'):cfg['PASCAL_REUSE']=str(o/'reuse.txt')
    if 'gate' in tag:cfg['PASCAL_GATE']='1'
    if tag.startswith('serial'):cfg['PASCAL_LONG_SERIAL']='1'
    stock=tag.startswith('stock')
    run(tag,'cuda' if stock else 'phase8',[sys.executable,src/'httpbench.py',tag],o/'raw'/(tag+'.jsonl'),{} if stock else cfg,limit=66,minfree=6000)
