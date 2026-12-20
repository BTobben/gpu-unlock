from run import *
# One more baseline to expose the cost of the cold first prefill.
test('prompt','s00',2)
for i in [2,3]:
    for task in (tasks[::-1] if i==2 else tasks):
        test(task,'ng3',i)
        if i==2:test(task,'ng1')
