from measure import *
# One change at a time on the same phase6 binary and plan.
tests={'base':{},'max':{},'one':{'CUDA_DEVICE_MAX_CONNECTIONS':'1'},'sixteen':{'CUDA_DEVICE_MAX_CONNECTIONS':'16'},'spin':{'PASCAL_CPU_WAIT':'spin'},'block':{'PASCAL_CPU_WAIT':'block'}}
orders=['base max one sixteen spin block','sixteen one block spin max base','block spin base max sixteen one']
for i,seq in enumerate(orders,1):
    for name in seq.split():
        if len(sys.argv)>1 and name not in sys.argv[1:]:continue
        bench(f'driver-{i}-{name}','phase6',tests[name],power=(name=='max'),n=64,r=2)
