from measure import *
for tag,a,b in [('joint',1,5),('tiles',6,13)]:
    run(tag,'cuda',['./compare',str(a),str(b)],o/'checks'/(tag+'.txt'),limit=65,minfree=6000)
