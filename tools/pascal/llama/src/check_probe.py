from measure import *
run('probe17','cuda',['./probe17'],o/'checks'/'attention.txt',limit=66,minfree=6000)
run('profile17','cuda',['./profile17'],o/'checks'/'stages.txt',limit=66,minfree=6000)
run('replica','cuda',['./probe17'],o/'checks'/'replica.txt',limit=66,minfree=6000)
