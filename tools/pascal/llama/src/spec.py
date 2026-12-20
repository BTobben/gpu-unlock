from measure import *
modes={'cuda':('cuda','./spec-stock','-',0),'p7':('phase7','./spec7','-',0),'p8':('phase8','./spec8','-',0)}
for w,exe8 in [('cuda','./spec-stock'),('phase8','./spec8')]:
    for kind in ['lookup','draft']:
        for k in (1,2,3):
            modes[('s' if w=='cuda' else 'f')+kind[0]+str(k)]=(w,exe8,kind,k)
modes['7l3']=('phase7','./spec7','lookup',3)
def test(task,name,i,cap=128):
    w,prog,kind,k=modes[name]
    tag=f'{task}-{i}-{name}'
    dest=o/'spec'/(tag+'.json')
    cfg={'PASCAL_FUSE':'1','PASCAL_HEAD':'7'} if w=='phase8' else {}
    if k and w=='phase8':cfg['PASCAL_MULTI']='1'
    if kind=='draft':kind=next(Path('models/draft').glob('*.gguf'))
    run(tag,w,[prog,gguf[0],kind,str(k),str(cap),src/(task+'.txt')],dest,cfg,limit=65,minfree=5700)
    d=json.loads(dest.read_bytes().decode(errors='replace'))
    print(tag,d['tokens'],round(d['tps'],2),round(d['total_tps'],2),d['accepted'],d['proposed'],d['steps'],d['ids'][:4],flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:
        for name in sys.argv[2:]:test(sys.argv[1],name,1)
    else:
        for i in range(1,4):
            for j,t in enumerate(('prompt','code','records')):
                variants='p8 fd3 fl3 cuda p7 sd3 sl3'.split()
                offset=(2*i+j)%len(variants)
                for name in variants[offset:]+variants[:offset]:test(t,name,i)
