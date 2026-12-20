from measure import *
for w in ('phase7','cuda','phase6'):
    dest=o/'checks'/('pilot-mode2.csv' if w=='phase7' else w+'.csv')
    run('quality-'+w,w,[exe[w],'quality',gguf[0]],dest,{'PASCAL_GQA':'2'} if w=='phase7' else {})
    assert len(list(csv.DictReader(dest.open())))==48
    print(w,flush=True)
for mode in ('0','2'):
    bench('pilot-'+mode,'phase7',{'PASCAL_GQA':mode},n=64,r=3)
