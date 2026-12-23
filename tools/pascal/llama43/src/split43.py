from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
model=json.loads((src/'modern.json').read_text())['q4']['name']
run('split43','cuda',['./replay43',B,Path('weights')/model],o/'joint.csv',
    cfg={'LD_PRELOAD':str(Path('split43.so').resolve())+':'+str(Path('joint43.so').resolve())},limit=65,minfree=6000)
