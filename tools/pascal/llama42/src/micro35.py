from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
run('micro35','cuda',['./micro35'],o/'micro.csv',limit=66,minfree=6000)
