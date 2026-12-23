from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
run('auxbench39','cuda',['./auxbench39'],o/'micro.csv',limit=66,minfree=6000)
