from measure import *
for i,order in enumerate(['phase6 cuda vulkan','cuda vulkan phase6','vulkan phase6 cuda'],1):
    for w in order.split():
        bench(f'steady-{i}-{w}',w,n=256,r=1)
