from measure import *
run('micro29','cuda',['./micro29'],o/'checks/micro29.csv',limit=66,minfree=6000)
run('native29','cuda',['./native29'],o/'checks/native29.csv',limit=66,minfree=6000)
run('head29','cuda',['./head29'],o/'checks/head29.csv',limit=66,minfree=6000)
