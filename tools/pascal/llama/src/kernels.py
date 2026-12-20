"""Reconcile three independent GPU sweeps with the server dispatch."""
import statistics as st

def kernel_stats(o):
    shapes={(3584,3584),(3584,512),(3584,18944),(18944,3584),(3584,152064)}
    def size(k,r):return k*r//256*210 if r==152064 else k*r//32*18
    def choice(k,r,n):
        if r==152064:return 4 if n==3 else 6
        if k==18944:return 8 if n==2 else 0
        if r==18944:return 7 if n==1 else 8
        return 3 if r==512 and n==3 else 0
    runs=[]
    for tag in ('matrix','replica','validation'):
        times={};restored=set()
        for line in (o/'checks'/(tag+'.txt')).read_text().splitlines()[1:]:
            w=line.split()
            if w[0]=='restored':
                k,r,b=map(int,w[1:])
                assert b==size(k,r) and (k,r) not in restored
                restored.add((k,r))
                continue
            k,r,n,b,v=map(int,w[:5])
            key=k,r,n,v
            assert key not in times and (k,r) in shapes and 1<=n<=3 and 0<=v<=8
            assert b==size(k,r) and int(w[6])==n*r and 0<float(w[5])<100000
            times[key]=float(w[5])
        assert len(times)==135 and restored==shapes
        runs.append(times)
    results=[]
    for k,r in sorted(shapes):
        for n in (1,2,3):
            v=choice(k,r,n)
            old=[x[k,r,n,0] for x in runs]
            new=[x[k,r,n,v] for x in runs]
            results.append(dict(k=k,rows=r,columns=n,variant=v,ref_us=old,selected_us=new,
                reduction_pct=100*(1-st.mean(new)/st.mean(old))))
    return results
