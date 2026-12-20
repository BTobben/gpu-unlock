from spec import test
# Repeat both direct and lookup with three proposals in reverse order.
for i in [2,3]:
    for task in ('records','prompt','code'):
        for name in (['fl3','p8'] if i==2 else ['p8','fl3']):
            test(task,name,i)
