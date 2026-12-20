from run import *
path=o/'events.csv'
if not (o/'checks/events.txt').exists():path.write_text('columns,shape,k,rows,mode,round,us,bit_equal\n')
run('events','phase8',['./spec9',gguf[0],'lookup','3','128',src/'prompt.txt'],o/'checks/events.txt',
    {'PASCAL_FUSE':'1','PASCAL_HEAD':'7','PASCAL_MULTI':'1','PASCAL_EVENTS':str(path)},limit=64)
