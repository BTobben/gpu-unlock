from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
model=json.loads((src/'modern.json').read_text())['q4']['name']
run('locate44','cuda',['./locate44',B,Path('weights')/model],o/'layers.csv',
    cfg={"GGML_CUDA_DISABLE_GRAPHS":"1",'LD_PRELOAD':str(Path("trace44.so").resolve())+":"+str(Path("joint43.so").resolve())+":"+str(Path("rope44.so").resolve())},limit=65,minfree=6000)
