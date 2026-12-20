from measure import *
tasks=['prompt','koffie','trein','brief','stad']
def test(task,name,i=1,cap=128,extra=None):
    stock=name.startswith('s')
    w='cuda' if stock else 'phase8'
    new=name.startswith(('n','sa','na','nc','nl','nd','nf','nt','sv','nv'))
    prog='./stock9' if stock and new else './spec9' if new else './spec-stock' if stock else './spec8'
    cfg={'PASCAL_FUSE':'1','PASCAL_HEAD':'7'} if not stock else {}
    tag=f'{task}-{i}-{name}'
    k=int(name[-1])
    method=name[1]
    if method=='w':
        prog='./steady-stock' if stock else './steady9';new=True
    if method=='b':
        prog='./budget-stock' if stock else './budget9';new=True
    if method=='g':
        prog='./gram-stock' if stock else './gram9';new=True
    if k and not stock:cfg['PASCAL_MULTI']='1'
    mode='-' if not k else 'lookup' if method in 'lvgbw' else next(Path('models/draft').glob('*.gguf'))
    if new:cfg['PASCAL_ALGO']='b' if method=='w' else method
    if new and not stock:cfg["PASCAL_PROFILE"]=str(o/"profile.txt")
    if extra:cfg.update(extra)
    dest=o/'raw'/(tag+'.json')
    run(tag,w,[prog,gguf[0],mode,str(k),str(cap),src/(task+'.txt')],dest,cfg,limit=66,minfree=5700)
    d=json.loads(dest.read_bytes().decode(errors='replace'))
    print(tag,d['tokens'],round(d['tps'],2),round(d['total_tps'],2),d['accepted'],d['proposed'],d['steps'],round(1000*d['verify_s']/d['steps'],2),flush=True)
if __name__=='__main__':
    for j,task in enumerate(tasks):
        ms=sys.argv[1:];s=j%len(ms)
        for name in ms[s:]+ms[:s]:test(task,name)
