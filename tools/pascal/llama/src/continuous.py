"""One longer single-token decode in a single process, independently of the short benchmarks."""
from runs import *
assert key=='7B-Q4' and len(sys.argv)==2
tag='continuous384'
dst=out/(tag+'.json')
if not dst.exists():
    check('phase5',tag,dst,['-m',models[0],'-ngl','99','-p','0','-n','384','-r','1','-t','8','-b','128','-ub','128','-o','json'],60)
a,=json.loads(dst.read_text())
assert a['n_gen']==384 and a['n_depth']==0
print(a['samples_ts'])
