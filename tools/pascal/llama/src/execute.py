"""One GPU at a time. Save complete runs only."""
import os,subprocess as sp,sys,time,json,csv,ctypes as c,fcntl
from pathlib import Path
src=Path(__file__).resolve().parent
key=sys.argv[1]
out=Path(os.environ['O'])/key
out.mkdir(exist_ok=True,parents=True)
models=sorted((Path('models')/key).glob('*.gguf'))
def run(cmd,tag,file,env={},start=65):
    with open('gpu.lock','w') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX)
        return measure(cmd,tag,file,env,start)
def measure(cmd,tag,file,env,limit):
    arg=dict(os.environ,LAYERS='99')
    for x in ('PASCAL_TABLE','GGML_CUDA_DISABLE_GRAPHS','P4_PROFILE'):arg.pop(x,None)
    arg.update(env)
    lib=c.CDLL('libnvidia-ml.so.1')
    handle=c.c_void_p()
    assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(handle))==0
    def read(name,*a):
        v=c.c_uint()
        assert getattr(lib,'nvmlDeviceGet'+name)(handle,*a,c.byref(v))==0
        return v.value
    class RAM(c.Structure):_fields_=[(i,c.c_ulonglong) for i in ('total','free','used')]
    def free():
        ram=RAM()
        assert lib.nvmlDeviceGetMemoryInfo(handle,c.byref(ram))==0
        return ram.free//1048576
    deadline=time.monotonic()+120
    while read('Temperature',0)>limit or free()<(5240 if key.endswith('Q5') else 4600):
        time.sleep(1)
        if time.monotonic()>deadline:raise RuntimeError(('VRAM or cooling',free(),read('Temperature',0)))
    log=Path(tag+'.log')
    tmp=Path(tag+'.partial')
    print(key,tag,time.strftime('%T'),flush=True)
    t0=time.monotonic()
    with log.open('w') as f,tmp.open('w') as g,(out/'sensors.csv').open('a') as h:
        w=csv.writer(h)
        if h.tell()==0:w.writerow(['run','sec','temp_C','sm_MHz','mem_MHz','power_W','free_MiB','fan_pct'])
        p=sp.Popen(cmd,stdout=g,stderr=f,env=arg)
        try:
            while p.poll() is None:
                t=read('Temperature',0); mb=free(); s=round(time.monotonic()-t0,3)
                w.writerow([tag,s,t,read('ClockInfo',1),read('ClockInfo',2),read('PowerUsage')/1000,mb,read('FanSpeed')])
                h.flush()
                if t>=81 or mb<135 or s>270:raise RuntimeError(('Guard',t,mb,s))
                time.sleep(.28)
        finally:
            if p.poll() is None:p.terminate();p.wait()
            lib.nvmlShutdown()
    msg=log.read_text(errors='replace')
    if p.returncode:raise RuntimeError(msg[-1400:])
    tmp.replace(file)
    with (out/'dispatch.txt').open('a') as f:
        print(tag,*dict.fromkeys(x for x in msg.splitlines() if any(i in x for i in ['Device 0:','P4 calls','K_PLAN calls','offloaded ','model buffer size','CUDA0 KV buffer size'])),sep='\n',file=f)
    log.unlink()
    return msg
if __name__=='__main__':
    assert len(models)==2
    run(['./reference','quality',models[0]],'reference-quality',out/'reference.csv')
    assert len((out/'reference.csv').read_text().splitlines())==49
    run(['./reference','-m',models[0],'-ngl','99','-p','128','-n','16','-r','1','-t','8','-b','128','-ub','128','-o','json'],'warm',out/'warm.json')
