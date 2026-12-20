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
    arg=dict(os.environ,LAYERS=str(layers))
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
    while read('Temperature',0)>limit or free()<minimum:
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
                if t>=81 or mb<120 or s>300:raise RuntimeError(('Guard',t,mb,s))
                time.sleep(.4)
        finally:
            if p.poll() is None:p.terminate();p.wait()
            lib.nvmlShutdown()
    msg=log.read_text(errors='replace')
    if p.returncode:raise RuntimeError(msg[-1400:])
    tmp.replace(file)
    with (out/'dispatch.txt').open('a') as f:
        print(tag,*dict.fromkeys(x for x in msg.splitlines() if any(i in x for i in ['Device 0:','P4 calls','P5 ','K_PLAN calls','offloaded ','model buffer size','CUDA0 KV buffer size'])),sep='\n',file=f)
    log.unlink()
    return msg
import re,itertools,shutil
primary=key in ('7B-Q4','7B-Q5')
layers=int(os.environ.get('Q8_LAYERS','26')) if key=='7B-Q8' else 99
minimum=5200 if key.endswith('Q5') else 4700
if key=='7B-Q8':minimum=layers*237+640
spec=json.loads((src/'models.json').read_text())[key]
assert [f.name for f in models]==[i['name'] for i in spec]
assert all(p.stat().st_size==i['size'] for p,i in zip(models,spec))
if not (out/'phase4.txt').exists():
    shutil.copyfile(src/('old5.txt' if key.endswith('Q5') else 'old4.txt'),out/'phase4.txt')
def select():
    if not (out/'tune.csv').exists():
        run(['./tune',*models],'tuning',out/'tune.csv',start=69)
    sp.run([sys.executable,src/'choose.py',key],check=True)
modes=['stock','phase4','phase5']
def check(m,tag,dst,cmd,limit):
    if dst.exists():return
    env={} if m=='stock' else {'PASCAL_TABLE':str(out/(m+'.txt'))}
    for retry in range(3):
        try:
            msg=run(['./'+m,*cmd],tag,dst,env,start=max(53,limit-5*retry))
            break
        except RuntimeError as err:
            if "Guard" not in str(err) or retry==2:raise
            print('Dropped',tag,err,flush=True)
            sf=out/'sensors.csv'
            sf.write_text(sf.read_text().replace('\n'+tag+',','\nrejected'+str(retry)+'-'+tag+','))
            time.sleep(10)
    if m=='phase5' and (not re.search('P5 calls=.+hits=[1-9]',msg) or not re.search('P5 pack tensors=[1-9]',msg)):
        dst.unlink()
        raise RuntimeError(msg[-500:])
def validate():
    select()
    for m in modes:
        dst=out/(m+'-quality.csv')
        check(m,'quality-'+m,dst,['quality',models[0]],70)
        assert len(dst.read_text().splitlines())==49 and dst.read_bytes()==(out/'stock-quality.csv').read_bytes(),(key,m)
    print('quality OK',key,flush=True)
def experiment(test,depth,repeat,rounds,count,kv='f16',gpu=None):
    if gpu is None:gpu=layers
    for i,seq in enumerate([modes,modes[1:]+modes[:1],modes[2:]+modes[:2]][:rounds],1):
        for m in seq:
            tag=f'{test}-{i}-{m}'
            dst=out/(tag+'.json')
            cmd=['-m',models[0],'-ngl',str(gpu),'-p','0','-n',str(count),'-d',str(depth),'-r',str(repeat),'-t','8','-b','128','-ub','128','-o','json']
            if kv!='f16':cmd+=['-ctk',kv,'-ctv',kv,'-fa','1']
            check(m,tag,dst,cmd,(59 if depth>=4096 else 61) if depth else (61 if key=='7B-Q8' else (69 if primary else 65)))
            data=json.loads(dst.read_text())
            assert len(data)==1
            q=data[0]
            assert q['n_depth']==depth and q['n_gen']==count and q['n_gpu_layers']==gpu and q['build_number']==13525 and len(q['samples_ts'])==repeat and 'CUDA' in q['backends']
            print(key,tag,q['samples_ts'],flush=True)
for task in sys.argv[2:]:
    if task=='main':
        validate()
        experiment('tg64',0,2 if primary else 3,3 if primary else 1,64)
    elif task=='control':
        experiment('tg128',0,1,3,128)
    elif task=='context':
        experiment('d2048',2048,2,1,64)
    elif task=='long':
        experiment('d4096',4096,2,1,64)
    elif task=='cache':
        experiment('kv4096',4096,2,1,64,'q8_0')
    else:raise ValueError(task)
