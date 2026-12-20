from measure import *
for w,kv in [('cuda','f16'),('vulkan','f16'),('phase6','f16'),('phase6','q8_0'),('vulkan','q8_0'),('cuda','q8_0')]:
    key=w+'-'+kv
    if len(sys.argv)>1 and key not in sys.argv[1:]:continue
    dest=o/'context'/(key+'.csv')
    binary='./vulkan/ctx-vulkan' if w=='vulkan' else './ctx-'+w
    run(key,w,[binary,gguf[0],kv],dest,limit=68,minfree=(6400 if kv=='f16' else 5400))
    data=list(csv.DictReader(dest.open()))
    assert [int(r['position']) for r in data]==[8192,8256,16384,16448]
    print(key,[round(float(r['tps']),2) for r in data],flush=True)
