"""Measure reference and Pascal K-quant test runner with fixed offload and matched settings."""
import csv,json,os,re,subprocess as sp,sys,time,statistics
from pathlib import Path
src=Path(__file__).resolve().parent
key=sys.argv[1]
followup=sys.argv[3:]==['check']
d=Path(os.environ['O'])/key
if followup:
    assert key in ('1.5B-Q5','0.5B-Q4','0.5B-Q5')
    plan=(d/'plan.txt').read_bytes()
    d=d/'check'
    d.mkdir(exist_ok=True)
    (d/'plan.txt').write_bytes(plan)
d.mkdir(parents=True,exist_ok=True)
ngl=sys.argv[2] if len(sys.argv)>2 else '99'
model=sorted((Path('models')/key).glob('*.gguf'))
assert len(model)==len(json.loads((src/'models.json').read_text())[key])
env=dict(os.environ,LAYERS=ngl)
env.pop('PASCAL_TABLE',None)
def readgpu():
    return sp.check_output(['nvidia-smi','--query-gpu=temperature.gpu,pstate,clocks.mem,clocks.sm,power.draw,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
def run(cmd,tag,file,custom=False):
    gpu=readgpu()
    ceiling=69 if key.startswith("7B") or key=="3B-Q5" else 67 if key=="3B-Q4" else 75
    if int(gpu[0])>ceiling:
        while int(gpu[0])>min(71,ceiling):
            time.sleep(1.5)
            gpu=readgpu()
    log=Path(key+'-'+tag+'.log')
    config=dict(env)
    if custom: config['PASCAL_TABLE']=str(d/'plan.txt')
    start=time.monotonic()
    with file.open('w') as stream, log.open('w') as err, (d/'sensors.csv').open('a') as f:
        writer=csv.writer(f)
        if f.tell()==0: writer.writerow(['run','sec','temp_C','pstate','mem_MHz','sm_MHz','power_W','free_MiB','util_pct'])
        p=sp.Popen(cmd,env=config,stdout=stream,stderr=err)
        try:
            while p.poll() is None:
                gpu=readgpu()
                writer.writerow([tag,round(time.monotonic()-start,3),*gpu])
                if int(gpu[0])>=81 or int(gpu[5])<125: raise RuntimeError(f'Stop {key} {tag} {gpu}')
                time.sleep(.36)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
    msg=log.read_text(errors='replace')
    if p.returncode: raise RuntimeError(tag+' '+msg[-1400:])
    if custom and not re.search(r'q[0-9]+=[1-9]',msg): raise RuntimeError('No custom calls')
    info=[line for line in msg.splitlines() if any(token in line for token in ['Device 0:','K_PLAN ','offloaded ','model buffer size','- type ','n_embd ','n_ff ','n_layer ','CUDA0 KV buffer size'])]
    with (d/'dispatch.txt').open('a') as f: print(tag,*dict.fromkeys(info),sep='\n',file=f)
    log.unlink()
    print(key,tag,round(time.monotonic()-start,1),'s',flush=True)
if not (d/'plan.txt').exists():
    run(['./tune',*model],'tune',d/'tune.csv')
    sp.run([sys.executable,src/'choose.py',d],check=True)
if not (d/'plan.txt').stat().st_size: raise RuntimeError('No eligible kernel')
if not followup:
    for mode in ('stock','pascal'):
        path=d/('quality-'+mode+'.csv')
        if not path.exists() or len(path.read_text().splitlines())!=49:
            run(['./reference' if mode=='stock' else './experiment','quality',model[0]],'quality-'+mode,path,mode=='pascal')
    q=(d/'quality-stock.csv').read_bytes()
    assert len(q.splitlines())==49 and q==(d/'quality-pascal.csv').read_bytes(), 'Quality mismatch'
def measure(tag,mode,count):
    path=d/(tag+'.json')
    if path.exists():
        try:
            rows=json.loads(path.read_text())
            if len(rows)==2 and all(len(r['samples_ts'])==count and r['n_gpu_layers']==int(ngl) for r in rows): return
        except json.JSONDecodeError:
            pass
    exe='./reference' if mode=='stock' else './experiment'
    args=[exe,'-m',model[0],'-ngl',ngl,'-p','128','-n','64','-r',str(count),'-b','128','-ub','128','-t','8','-o','json']
    for attempt in range(3):
        try:
            run(args,tag,path,mode=='pascal')
            break
        except RuntimeError as err:
            if not str(err).startswith('Stop ') or attempt==2 or int(readgpu()[5])<125: raise
            print('Excluded interrupted run',err,flush=True)
            time.sleep(12+attempt*7)
    results=json.loads(path.read_text())
    assert len(results)==2 and all(r['backends']=='CUDA' and r['build_number']==13525 and r['n_gpu_layers']==int(ngl) and len(r['samples_ts'])==count for r in results)
    print([round(r['avg_ts'],2) for r in results],flush=True)
if followup:
    import itertools
    for i,seq in enumerate(itertools.permutations(('stock','control','pascal')),1):
        for mode in seq: measure(f'{i}-{mode}',mode,2)
    print('CHECK_COMPLETE',key,flush=True)
    sys.exit(0)
# First call also warms up any model-specific kernels. Exclude from paired data.
reps=1 if key.startswith('7B') else 2
measure('control','control',reps)
for i in range(1,5):
    for mode in (['stock','pascal'] if i in (1,4) else ['pascal','stock']):
        measure(f'{i}-{mode}',mode,reps)
print('COMPLETE',key,flush=True)
