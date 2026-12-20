from measure import *
modes={'ref':(0,0),'head':(0,7),'bias':(3,7),'fuse':(1,0),'both':(1,7),'wide':(2,7)}
for i,seq in enumerate(('ref both bias head wide fuse','fuse wide head bias both ref','bias fuse both wide ref head'),1):
    for name in seq.split():
        f,h=modes[name]
        bench('screen-'+str(i)+'-'+name,'phase8',{'PASCAL_FUSE':str(f),'PASCAL_HEAD':str(h)})
