from measure import *
for mode in ('attention','single','neural','direct','duo','trio'):
    tag='api-'+mode
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/(tag+'.json'),{'PASCAL_MODE17':mode},limit=66,minfree=6000)
