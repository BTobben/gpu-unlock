from measure import *
for mode in ('attention','combined','single','neural','adaptive'):
    tag='api-'+mode
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/(tag+'.json'),{'PASCAL_MODE16':mode},limit=66,minfree=6000)
