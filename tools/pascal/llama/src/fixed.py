from run import *
for i,seq in enumerate((['old','new','stock'],['stock','new','old'],['new','old','stock']),1):
    for w in seq:
        key=f'fixed-{i}-{w}'
        cfg={'PASCAL_FIX':'1','PASCAL_FUSE':'1','PASCAL_HEAD':'7','PASCAL_MULTI':'1'}
        if w=='old':cfg['PASCAL_SERIAL']='1'
        if w=='new':cfg['PASCAL_PROFILE']=str(o/'profile.txt')
        f=o/'checks'/(key+'.csv')
        run(key,'cuda' if w=='stock' else 'phase8',['./stock9' if w=='stock' else './spec9',gguf[0],'lookup','3','128',src/'prompt.txt'],f,cfg,limit=66)
        r=list(csv.reader(f.open()));assert len(r)==48
        print(key,[round(st.median(float(x[2]) for x in r if int(x[0])==n),3) for n in range(1,5)],flush=True)
        if w=='new' and i==1:
            assert [x[3] for x in r]==[x[3] for x in csv.reader((o/'checks/fixed-1-old.csv').open())]
