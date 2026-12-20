from execute import *
import itertools,re
assert len(models)==2
for i in ('actual3','phase4','validate','stock'):
    assert (out/'reference.csv').read_bytes()==(out/(i+'-quality.csv')).read_bytes()
assert json.loads((out/'placement.json').read_text())['selected_layers']==29
assert len((out/'reference.csv').read_text().splitlines())==49
modes=('stock','phase3','phase4')
exe={'stock':'./reference','phase3':'./phase3','phase4':'./experiment'}
def bench(i,m,n=64,extra=''):
    tag=f'tg{n}-{i}-{m}'+extra
    file=out/(tag+'.json')
    if not file.exists():
        cmd=[exe[m],'-m',models[0],'-ngl','99','-p',('128' if n==64 else '0'),'-n',str(n),'-r','1','-t','8','-b','128','-ub','128','-o','json']
        cfg={} if m=='stock' else {'PASCAL_TABLE':str(out/(m+'.txt'))}
        for attempt in range(3):
            try:
                msg=run(cmd,tag,file,cfg,start=(64 if n==64 else 60)-attempt*3)
                break
            except RuntimeError as err:
                if 'Guard' not in str(err) or attempt==2:raise
                print('Interrupted',err,flush=True)
                time.sleep(10)
        if m=='phase3':assert re.search(r'q[456]=[1-9]',msg)
        if m=='phase4':assert re.search(r'hits=[1-9]',msg)
    data=json.loads(file.read_text())
    assert len(data)==(2 if n==64 else 1)
    assert all(r['backends']=='CUDA' and r['n_gpu_layers']==99 and r['build_number']==13525 and len(r['samples_ts'])==1 for r in data)
    assert data[-1]['n_gen']==n
    print(tag,[round(r['avg_ts'],2) for r in data],flush=True)
if sys.argv[2]=='primary':
    for i,seq in enumerate(itertools.permutations(modes),1):
        for m in seq:bench(i,m)
elif sys.argv[2]=='long':
    for i,seq in enumerate([('stock','phase4'),('phase4','stock'),('phase4','stock'),('stock','phase4')],1):
        for m in seq:bench(i,m,128)
else: raise SystemExit(2)
print('COMPLETE',key,sys.argv[2],flush=True)
