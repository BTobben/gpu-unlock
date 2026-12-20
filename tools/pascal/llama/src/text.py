"""One real prompt for each main model, deterministic greedy decoding."""
from runs import *
assert primary and len(sys.argv)==2
prompt=(src/'prompt.txt').read_text()
a=['--offline','-m',models[0],'-ngl','99','-c','512','-b','128','-ub','128','-t','8','-s','61','--temp','0','--no-display-prompt','--simple-io','-no-cnv','--perf','-n','64','-p',prompt]
for m in modes:
    dst=out/('text-'+m+'.txt')
    if not dst.exists():
        cmd=str(Path(os.environ['B'])/'llama-completion') if m=='stock' else './'+m+'-completion'
        env={} if m=='stock' else {'PASCAL_TABLE':str(out/(m+'.txt'))}
        msg=run([cmd,*a],'text-'+m,dst,env,start=69)
        perf='\n'.join(l for l in msg.splitlines() if 'eval time' in l or 'P5 ' in l or 'P4 ' in l)
        print(perf,flush=True)
        (out/('perf-'+m+'.txt')).write_text(perf+'\n')
        if m=='phase5':assert re.search('P5 calls=.+hits=[1-9]',perf)
    assert len(dst.read_bytes())>60 and dst.read_bytes()==(out/'text-stock.txt').read_bytes()
