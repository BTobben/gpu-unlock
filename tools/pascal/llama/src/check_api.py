from measure import *
for mode in ('stock','pick','replay','select','hybrid'):
    tag='api-'+mode
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/(tag+'.json'),{'PASCAL_MODE19':mode} if mode!='stock' else {},limit=66,minfree=6000)
