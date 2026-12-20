from measure import *
conf={'PASCAL_FUSE':'1','PASCAL_HEAD':'7'}
for i,seq in enumerate(('phase7 cuda phase8','phase8 phase7 cuda','cuda phase8 phase7'),1):
    for w in seq.split():
        key='series-'+str(i)+'-'+w
        dst=o/'bench'/(key+'.json')
        cmd=[exe[w],'-m',gguf[0],'-ngl','99','-p','0','-n','64,256','-b','128','-ub','128','-t','8','-r','1','-o','json']
        run(key,w,cmd,dst,conf if w=='phase8' else {},limit=63)
        rows=json.loads(dst.read_text())
        assert [x['n_gen'] for x in rows]==[64,256]
        assert all(x['n_depth']==0 and x['n_gpu_layers']==99 and 'CUDA' in x['backends'] and x['build_number']==13525 for x in rows)
        print(key,[x['samples_ts'] for x in rows],flush=True)
