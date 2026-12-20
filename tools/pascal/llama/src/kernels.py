"""Reconcile synthetic comparisons, stage measurements and selected paths."""
import re,statistics
def kernel_stats(o):
    modes=list(map(int,re.search(r'choices17\[3\] = \{([0-9, ]+)\}',(o/'src/plan17.h').read_text())[1].split(',')))
    rows={}
    for line in (o/'checks/attention.txt').read_text().splitlines()[1:]:
        length,n,mode,diff,err,us=line.split()
        assert int(diff)==0 and float(err)==0 and float(us)>0
        key=(int(length),int(n),int(mode))
        assert key not in rows
        rows[key]=float(us)
    assert set(rows)=={(L,n,k) for L in (8192,8448,12544,16384,16640) for n in (1,2,3) for k in (-1,4,5,*range(7,24))}
    repeat={}
    for line in (o/'checks/replica.txt').read_text().splitlines()[1:]:
        length,n,mode,diff,err,us=line.split()
        assert int(diff)==0 and float(err)==0 and float(us)>0
        key=(int(length),int(n),int(mode))
        assert key not in repeat
        repeat[key]=float(us)
    assert rows.keys()==repeat.keys()
    stage={}
    for line in (o/'checks/stages.txt').read_text().splitlines()[1:]:
        l,n,k,seed,diff,*times=line.split()
        key=tuple(map(int,(l,n,k,seed)))
        assert key not in stage and int(diff)==0 and len(times)==4 and min(map(float,times))>0
        stage[key]=list(map(float,times))
    assert set(stage)=={(L,n,k,s) for L in (8448,16640) for n in range(1,4) for k in (5,modes[n-1]) for s in (0,87,239,511)}
    rates=[]
    for L in (8192,8448,12544,16384,16640):
        for n,k in enumerate(modes,1):
            old=rows[L,n,4 if n==1 else 5]
            new=rows[L,n,k]
            item=dict(length=L,columns=n,mode=k,old_us=old,new_us=new,time_saved_pct=100*(1-new/old),serial_us=rows[L,n,-1])
            item.update(repeat_old_us=repeat[L,n,4 if n==1 else 5],repeat_new_us=repeat[L,n,k])
            if L in (8448,16640):
                for code in (5,k):
                    r=[ts for (l,w,m,s),ts in stage.items() if (l,w,m)==(L,n,code)]
                    item['stages_us_'+str(code)]=dict(zip(('dot','softmax','value','combine'),map(statistics.median,zip(*r))))
            rates.append(item)
    return dict(sweep=len(rows),replica=len(repeat),extra=len(stage),modes=modes,rates=rates)
