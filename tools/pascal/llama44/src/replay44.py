from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
model=json.loads((src/'modern.json').read_text())['q4']['name']
run('replay44','cuda',['./replay44',B,Path('weights')/model],o/'joint.csv',
    cfg={'LD_PRELOAD':str(Path("joint43.so").resolve())+":"+str(Path("rope44.so").resolve())},limit=65,minfree=6000)
