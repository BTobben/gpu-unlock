from measure import *
for name in ('driver','checks'):(o/name).mkdir(exist_ok=True,parents=True)
run('micro37','cuda',['./micro37'],o/'micro.csv',limit=66,minfree=6000)
