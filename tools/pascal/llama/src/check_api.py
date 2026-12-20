from measure import *
for tag,file,mode in [('api','api.json','both'),('api-q4','api-q4.json','q4')]:
    run(tag,'cuda',[sys.executable,src/'api.py'],o/'checks'/file,{'PASCAL_MATRIX14':mode},limit=66,minfree=6000)
