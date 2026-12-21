"""One-second device process samples. Save category totals, never process IDs or command lines."""
import os,subprocess as sp,sys,time,csv,signal
from pathlib import Path
assert __debug__
path=Path(sys.argv[1])
p=sp.Popen(['stdbuf','-oL','nvidia-smi','pmon','-s','um','-d','1'],stdout=sp.PIPE,text=True)
def stop(*unused):
    if p.poll() is None:p.terminate()
signal.signal(signal.SIGTERM,stop)
signal.signal(signal.SIGINT,stop)
try:
    with path.open('x') as out:
        w=csv.writer(out)
        w.writerow(['time_ns','clock','group','fb_MiB','sm_pct','mem_pct','enc_pct','dec_pct'])
        head=[]
        for line in p.stdout:
            a=line.split()
            if not a:continue
            if a[0]=='#':
                if 'gpu' in a and 'command' in a:
                    head=a[1:]
                    assert all(k in head for k in ('sm','mem','fb','enc','dec'))
                continue
            if not head:continue
            row=dict(zip(head,a))
            if row['gpu']!='0' or row['pid']=='-':continue
            name=row['command'].lower()
            group={'teams':'teams','rusty-teams':'teams','llama-server':'server','gnome-shell':'desktop','firefox':'firefox'}.get(name,'other')
            w.writerow([time.time_ns(),time.strftime('%T'),group,*[row[k] for k in ('fb','sm','mem','enc','dec')]])
            out.flush()
finally:
    stop()
    p.wait(timeout=5)
