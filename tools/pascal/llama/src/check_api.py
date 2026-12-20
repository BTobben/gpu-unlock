from measure import *
for tag,file,mode in [('api','api.json','attention'),('api-combined','api-combined.json','combined')]:
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/file,{'PASCAL_MODE15':mode},limit=66,minfree=6000)
