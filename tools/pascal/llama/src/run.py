"""Run from the build directory with B, C, LD_LIBRARY_PATH and CUDA_CACHE_PATH set."""
from pathlib import Path
import os, sys, json, subprocess, time, csv, re
out = Path(sys.argv[1])
out.mkdir(parents=True,exist_ok=True)
model = 'qwen2.5-0.5b-instruct-q8_0.gguf'
def invoke(mode, args, name):
    binary = './experiment' if mode != 'stock' else './reference'
    env = dict(os.environ,PASCAL_Q8=str(int(mode=='pascal')))
    t = time.time()
    with (out / name).open('w') as f:
        p = subprocess.run([binary,*args],stdout=f,stderr=subprocess.PIPE,env=env,text=True,check=True)
    stats = [line for line in p.stderr.splitlines() if 'PAS_CALLED' in line or 'offloaded ' in line or 'Device 0:' in line]
    if mode=='pascal' and not re.search(r'CUSTOM=[1-9]',p.stderr):
        raise RuntimeError('No custom calls')
    with (out/'run.log').open('a') as log:
        print(name,round(t,3),round(time.time(),3),*stats,file=log)
    if name.endswith('.json'):
        d=json.loads((out/name).read_text())
        assert all(i['backends']=='CUDA' and i['build_number']==13525 for i in d)
        print(name, [round(i['avg_ts'],2) for i in d],flush=True)

modes=['stock','control','pascal']
if 'quality' in sys.argv:
    for mode in modes:
        invoke(mode,['quality',model],f'quality-{mode}.csv')
    exit()
# All permutations, each variant twice in every position.
import itertools
for i,order in enumerate(itertools.permutations(modes)):
    for mode in order:
        temp=int(subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits']))
        if temp>=78: raise RuntimeError(f'Thermal stop at {temp} C')
        invoke(mode,['-m',model,'-ngl','99','-p','128','-n','64','-r','3','-o','json'],f'{i+1}-{mode}.json')
        time.sleep(0.5)
