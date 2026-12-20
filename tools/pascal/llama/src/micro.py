from measure import *
tag='micro'+(sys.argv[1] if len(sys.argv)>1 else '')
dest=o/(tag+'.csv')
run(tag,'cuda',['./micro'],dest,limit=68)
rows=list(csv.DictReader(dest.open()))
for q in ('f16','q8_0'):
    for n in ('256','8448','16640'):
        r=[x for x in rows if x['cache']==q and x['length']==n]
        print(q,n,{m:round(st.median(float(x['us']) for x in r if x['mode']==m),2) for m in sorted(set(x['mode'] for x in r))},max(float(x['max_abs']) for x in r))
