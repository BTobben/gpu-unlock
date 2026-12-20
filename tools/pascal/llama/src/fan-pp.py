"""Log the fan tachometer during a short stock inference run. Read-only sensors."""
from pathlib import Path
import subprocess as sp,os,csv,time,re,sys
o=Path(os.environ['O'])
m=next(Path('models/1.5B-Q4').glob('*.gguf'))
def nv(*args):
    return sp.check_output(['nvidia-settings',*args],text=True,stderr=sp.STDOUT).strip()
info=nv('-q','fans','-q','[gpu:0]/GPUFanControlState','-q','[fan:0]/GPUCurrentFanSpeedRPM')
(o/'fan-pp-info.txt').write_text(info+'\n')
print(info[:750],flush=True)
def sense():
    gpu=sp.check_output(['nvidia-smi','--query-gpu=temperature.gpu,fan.speed,power.draw,utilization.gpu,clocks.sm,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    rpm=nv('-t','-q','[fan:0]/GPUCurrentFanSpeedRPM')
    return [int(gpu[0]),int(gpu[1]),int(rpm),float(gpu[2]),*map(int,gpu[3:])]
command=['./reference','-m',str(m),'-ngl','99','-p','2048','-n','0','-r','18','-t','8','-b','128','-ub','128','-o','json']
with (o/'fan-pp.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['time_local','sec','phase','temp_C','fan_percent','fan0_rpm','power_W','util_pct','sm_MHz','free_MiB'])
    start=time.monotonic()
    def sample(phase):
        s=sense()
        elapsed=round(time.monotonic()-start,2)
        w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'),elapsed,phase,*s])
        f.flush()
        if int(elapsed)%4==0:print(elapsed,phase,s,flush=True)
        return s
    for i in range(10):
        s=sample('before')
        time.sleep(.42)
    assert s[0]<72 and s[2]>0 and s[-1]>1500
    runstart=time.monotonic()
    p=sp.Popen(command,stdout=sp.DEVNULL,stderr=sp.DEVNULL)
    reason='completed'
    try:
        while p.poll() is None:
            s=sample('load')
            if s[0]>=81 or s[2]<=0 or s[-1]<250 or time.monotonic()-runstart>28:
                reason='stopped at guard '+str(s)
                break
            time.sleep(.4)
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
    with (o/'fan-pp-info.txt').open('a') as log:
        print(' '.join(command),reason,'exit',p.returncode,sep='\n',file=log)
    print(reason,p.returncode,flush=True)
    for i in range(57):
        sample('after')
        time.sleep(.45)
