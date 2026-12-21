import os,subprocess as sp,collections,time
from pathlib import Path
procs=set()
for d in Path('/proc').glob('[0-9]*'):
 try:
    if Path(os.readlink(d/'exe')).name=='teams-for-linux':procs.add(d.name)
 except OSError:pass
print('Teams for Linux, processen bij de start van de controle',len(procs))
print('Lokale tijd / aan Teams for Linux toegewezen GPU-processen / MiB / gemeten server MiB')
p=sp.Popen(['stdbuf','-oL','nvidia-smi','pmon','-s','um','-c','5'],stdout=sp.PIPE,text=True)
header=None
seen=set()
n=mem=server=0
def emit():
    if seen:print(clock,n,mem,server)
for line in p.stdout:
 a=line.split()
 if not a:continue
 if a[0]=='#':
    if 'gpu' in a:header=a[1:]
    continue
 v=dict(zip(header,a))
 if v['pid'] in seen:
    emit()
    seen=set()
    n=mem=server=0
 if not seen:clock=time.strftime('%Y-%m-%d %H:%M:%S')
 seen.add(v['pid'])
 if v['pid'] in procs or v['command']=='teams-for-linux':
    n+=1;mem+=int(v['fb'])
 if v['command']=='llama-server':server+=int(v['fb'])
emit()
assert p.wait()==0 and procs
