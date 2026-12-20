"""Balanced validation at TG128. Run separately, without competing benchmarks."""
from pathlib import Path
import subprocess as sp, json, os, time, sys, re, csv
out=Path(sys.argv[1])
out.mkdir(exist_ok=False)
model='qwen2.5-0.5b-instruct-q8_0.gguf'
with (out/'telemetry.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['pair','backend','elapsed_s','pstate','mem_MHz','sm_MHz','temp_C','power_W','util_pct'])
    for pair in range(1,7):
        order=['stock','pascal'] if pair%2 else ['pascal','stock']
        for mode in order:
            env=dict(os.environ,PASCAL_Q8=str(int(mode=='pascal')))
            start=time.monotonic()
            exe='./experiment' if mode=='pascal' else './reference'
            name=f'{pair}-{mode}'
            with (out/(name+'.json')).open('w') as dst, (out/(name+'.log')).open('w') as log:
                p=sp.Popen([exe,'-m',model,'-ngl','99','-p','0','-n','128','-r','2','-o','json'],
                           stdout=dst, stderr=log, env=env)
                try:
                    while p.poll() is None:
                        s=sp.check_output(['nvidia-smi','--query-gpu=pstate,clocks.mem,clocks.sm,temperature.gpu,power.draw,utilization.gpu',
                            '--format=csv,noheader,nounits'],text=True).strip().split(', ')
                        writer.writerow([pair,mode,round(time.monotonic()-start,3),*s])
                        if int(s[3])>=80: raise RuntimeError('thermal stop')
                        time.sleep(.25)
                finally:
                    if p.poll() is None:
                        p.terminate()
                        p.wait()
            f.flush()
            if p.returncode: raise RuntimeError(name)
            data=json.loads((out/(name+'.json')).read_text())
            assert len(data)==1 and data[0]['n_gen']==128 and data[0]['backends']=='CUDA'
            info=(out/(name+'.log')).read_text()
            if mode=='pascal': assert re.search(r'CUSTOM=[1-9]',info)
            (out/(name+'.log')).write_text('\n'.join(l for l in info.splitlines() if 'Device 0:' in l or 'PAS_CALLED' in l)+'\n')
            print(name,data[0]['samples_ts'],flush=True)
            time.sleep(.7)
