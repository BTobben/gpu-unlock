from execute import *
assert len(models)==2
for variant in sys.argv[2:]:
    assert variant in ('phase3','phase4','stock','tune','actual3','validate')
    if variant=='tune':
        run(['./tune',*models],variant,out/'tune.csv',start=61)
        sp.run([sys.executable,src/'choose.py',out],check=True)
        continue
    env={}
    if variant!='stock':
        plan={'actual3':'phase3','validate':'phase4'}.get(variant,variant)
        env['PASCAL_TABLE']=str(out/(plan+'.txt'))
    profile=variant not in ('actual3','validate')
    if profile:env.update(GGML_CUDA_DISABLE_GRAPHS='1',P4_PROFILE=str(out/(variant+'-trace.csv')))
    dest=out/(variant+'-quality.csv')
    msg=run(['./phase3' if variant=='actual3' else './experiment','quality',models[0]],variant,dest,env)
    print(msg.splitlines()[-1],flush=True)
    assert (out/'reference.csv').read_bytes()==dest.read_bytes(), 'model output diverged'
    if profile:
        rows=list(csv.DictReader((out/(variant+'-trace.csv')).open()))
        assert len(rows)==40*197 and all(x['tensor'] for x in rows)
        assert all(len(set(r['tensor'] for r in rows if int(r['token'])==t))==197 for t in range(5,45))
