from spec import test
for i in [1,2,3]:
    for name in (['sd1','fd1'] if i%2 else ['fd1','sd1']):test('code',name,i)
