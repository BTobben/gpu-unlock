from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
run('attbench42','cuda',['./attbench42'],o/'micro.csv',limit=66,minfree=6000)
