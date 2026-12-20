from measure import *
for mode in ('duo','fast','base','trio','pair','pick'):
    tag='api-'+mode
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/(tag+'.json'),{'PASCAL_MODE18':mode},limit=66,minfree=6000)
