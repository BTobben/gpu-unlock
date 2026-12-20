from measure import *
for w in ('cuda','phase7'):
    run('fixed-'+w,w,[exe[w],'quality',gguf[0]],o/'checks'/(w+'.csv'))
    bench('warm-'+w,w,n=64,r=2)
