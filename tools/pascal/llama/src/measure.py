"""One physical card, fixed GGUF, continuous NVML telemetry and bounded runs."""
import os,sys,ctypes as c,csv,time,json,re,fcntl,subprocess as sp,signal,statistics as st
from pathlib import Path
src=Path(__file__).resolve().parent
o=Path(os.environ['O']);B=Path(os.environ['B']);C=Path(os.environ['C']);V=Path(os.environ['V'])
gguf=sorted(Path('models/7B-Q40').glob('*.gguf'))
assert len(gguf)==2
for f,m in zip(gguf,json.loads((src/'models.json').read_text())['7B-Q40']):assert f.name==m['name'] and f.stat().st_size==m['size']
gpu=c.CDLL('libnvidia-ml.so.1')
h=c.c_void_p()
assert gpu.nvmlInit_v2()==0 and gpu.nvmlDeviceGetHandleByIndex_v2(0,c.byref(h))==0
class RAM(c.Structure):_fields_=[(i,c.c_ulonglong) for i in ('total','free','used')]
class Util(c.Structure):_fields_=[(i,c.c_uint) for i in ('gpu','memory')]
def read(n,*a,wide=False):
    v=c.c_ulonglong() if wide else c.c_uint()
    ret=getattr(gpu,'nvmlDeviceGet'+n)(h,*a,c.byref(v))
    if ret and n=='CurrentClocksThrottleReasons':return -1
    assert not ret,(n,ret)
    return v.value
def free():
    m=RAM();assert gpu.nvmlDeviceGetMemoryInfo(h,c.byref(m))==0
    return m.free//1048576
def mode():
    return int(sp.check_output(['nvidia-settings','-t','-q','[gpu:0]/GPUPowerMizerMode'],text=True).strip())
def counters():
    s=sp.check_output(['nvidia-smi','-q','-d','PERFORMANCE'],text=True)
    return [int(re.search(k+r'\s*:\s*(\d+) us',s).group(1)) for k in ('SW Power Capping','HW Thermal Slowdown','HW Power Braking')]
def append(path,row):
    with path.open('a',newline='') as f:
        w=csv.DictWriter(f,fieldnames=row.keys())
        if f.tell()==0:w.writeheader()
        w.writerow(row)
def safeexit(signum,frame):raise KeyboardInterrupt
for sig in (signal.SIGTERM,signal.SIGHUP):signal.signal(sig,safeexit)
def run(tag,which,cmd,dest,cfg=None,limit=66,power=False,minfree=4600):
    if dest.exists():return
    env=dict(os.environ)
    for k in list(env):
        if k.startswith(('GGML_VK_','GGML_CUDA_','PASCAL_')) or k in ['CUDA_DEVICE_MAX_CONNECTIONS','CUDA_LAUNCH_BLOCKING']:env.pop(k,None)
    if which=='vulkan':env['LD_LIBRARY_PATH']=str(V)
    else:env['LD_LIBRARY_PATH']=f'{B}:{C}'
    if which in ('phase7','phase8'):env['PASCAL_TABLE']=str(o/'phase6.txt')
    if which in ("phase7","phase8"):env["PASCAL_GQA_TABLE"]=str(o/"fast.txt")
    if which=="phase7" and "ctx-phase7" in str(cmd[0]):env["PASCAL_WARM_CHECK"]="1"
    if cfg:env.update(cfg)
    with open('single.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        deadline=time.monotonic()+180
        while read('Temperature',0)>limit or free()<minfree:
            if time.monotonic()>deadline:raise RuntimeError(('cooling/VRAM',tag,read('Temperature',0),free()))
            time.sleep(.8)
        prior=mode()
        before=counters()
        t0=time.monotonic(); log=Path(tag+'.log');out=Path(tag+'.partial')
        try:
            assert not power
            actual=mode()
            print(time.strftime('%F %T'),tag,'mode',actual,flush=True)
            with log.open('w') as err,out.open('w') as f:
                p=sp.Popen(cmd,env=env,stdout=f,stderr=err)
                try:
                    while p.poll() is None:
                        elapsed=round(time.monotonic()-t0,3)
                        temp=read('Temperature',0);mb=free()
                        u=Util();assert gpu.nvmlDeviceGetUtilizationRates(h,c.byref(u))==0
                        append(o/'driver/sensors.csv',dict(run=tag,s=elapsed,local=time.strftime('%T'),temp_C=temp,free_MiB=mb,
                         gpu_pct=u.gpu,mem_busy_pct=u.memory,sm_MHz=read('ClockInfo',1),mem_MHz=read('ClockInfo',2),
                         power_W=read('PowerUsage')/1000,fan_pct=read('FanSpeed'),pstate=read('PerformanceState'),
                         pci_gen=read('CurrPcieLinkGeneration'),pci_width=read('CurrPcieLinkWidth'),
                         reasons=read('CurrentClocksThrottleReasons',wide=True)))
                        if temp>=81 or mb<140 or elapsed>800:raise RuntimeError(('guard',tag,temp,mb,elapsed))
                        time.sleep(.25)
                finally:
                    if p.poll() is None:p.terminate();p.wait(timeout=12)
        finally:
            assert mode()==prior
        assert mode()==prior
        diff=[b-a for a,b in zip(before,counters())]
        msg=log.read_text(errors='replace')
        if p.returncode:raise RuntimeError(msg[-1600:])
        if 'PASCAL_TABLE' in env:assert re.search(r'P[56] calls=\d+ hits=[1-9]',msg),msg[-400:]
        if which=="phase7" and "ctx-phase7" in str(cmd[0]):
            assert len(re.findall("P7 verify ",msg))==56
            assert re.search(r"P7 attention calls=\d+ hits=[1-9]",msg)
        if which=='phase8':assert 'P8 ' in msg,msg[-500:]
        if env.get('PASCAL_CPU_WAIT'):assert 'CUDA wait='+env['PASCAL_CPU_WAIT'] in msg
        append(o/'driver/conditions.csv',dict(run=tag,backend=which,mode_before=prior,mode_used=actual,mode_after=mode(),
              connections=env.get('CUDA_DEVICE_MAX_CONNECTIONS','default'),wait=env.get('PASCAL_CPU_WAIT','default'),
              cap_us=diff[0],thermal_us=diff[1],brake_us=diff[2],wall_s=round(time.monotonic()-t0,3)))
        with (o/'checks/runtime.txt').open('a') as f:
            print(tag,*[s for s in msg.splitlines() if any(t in s for t in ('eval time','P5 ','P6 ','P7 ','P8 ','CUDA wait=','offloaded ','model buffer size','KV buffer size','GeForce GTX','flash_attn =','flash_attn   '))],sep='\n',file=f)
        out.replace(dest)
        log.unlink()
exe={'cuda':'./stock','vulkan':'./vulkan/vk-stock','phase7':'./phase7','phase8':'./phase8'}
def bench(tag,which,options=None,power=False,n=64,r=2,pp=False):
    dst=o/'bench'/(tag+'.json')
    cmd=[exe[which],'-m',gguf[0],'-ngl','99','-p','128' if pp else '0','-n',str(n),'-b','128','-ub','128','-t','8','-r',str(r),'-o','json']
    run(tag,which,cmd,dst,options,limit=64 if pp or n>64 else 67,power=power)
    data=json.loads(dst.read_text())
    row=data[-1]
    assert row['build_number']==13525 and row['n_gen']==n and row['n_depth']==0 and row['n_gpu_layers']==99
    assert ('Vulkan' if which=='vulkan' else 'CUDA').lower() in row['backends'].lower(),row
    print(tag,row['samples_ts'],flush=True)
