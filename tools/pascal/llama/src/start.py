from measure import *
if not (o/'tune.csv').exists():
    run('tune','tune',['./tune',*gguf],o/'tune.csv',limit=64)
sp.run([sys.executable,src/'choose.py','.'],check=True)
run('check6','phase6',['./phase6','quality',gguf[0]],o/'checks/phase6.csv')
assert (o/'checks/phase6.csv').read_bytes()==(o/'checks/cuda.csv').read_bytes()
for i,seq in enumerate([['cuda','vulkan','phase5','phase6'],['phase5','phase6','vulkan','cuda'],['phase6','phase5','cuda','vulkan'],['vulkan','cuda','phase6','phase5']],1):
    for w in seq:bench(f'short-{i}-{w}',w,pp=True)
