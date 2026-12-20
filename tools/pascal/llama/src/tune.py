from measure import *
q=o/'q6.csv'
def test(name,f,h=0,extra={}):
    path=o/'checks'/(name+'.csv')
    run(name,'phase8',['./phase8','quality',gguf[0]],path,{'PASCAL_FUSE':str(f),'PASCAL_HEAD':str(h),**extra})
    a=list(csv.DictReader((o/'checks/phase7.csv').open()));b=list(csv.DictReader(path.open()))
    assert len(a)==len(b)==48
    print(name,'top1',sum(x['top1']==y['top1'] for x,y in zip(a,b)),'hash',sum(x['logits_hash']==y['logits_hash'] for x,y in zip(a,b)),flush=True)
test('tune',0,extra={'PASCAL_TUNE':str(q)})
d=list(csv.DictReader(q.open()));assert len(d)==99
times={};equal={}
for m in range(9):
    r=[x for x in d if int(x['mode'])==m]
    assert len(r)==11
    times[m]=st.median(float(x['us']) for x in r);equal[m]=all(int(x['bit_equal']) for x in r)
print('median_us',times,'equal',equal,flush=True)
best=min([m for m in range(1,9) if equal[m]],key=times.get)
(o/'head.txt').write_text(str(best)+'\n')
test('head',0,best)
test('fuse',1)
test('both',1,best)
test('wide',2,best)
test('bias',3,best)
