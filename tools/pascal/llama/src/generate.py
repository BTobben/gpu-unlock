"""One fixed greedy continuation through the real b13525 completion entry point."""
from execute import *
import re
prompt=('<|im_start|>system\nJe bent een behulpzame assistent.<|im_end|>\n'
        '<|im_start|>user\nLeg in het Nederlands uit hoe een windmolen elektriciteit opwekt. '
        'Geef vijf concrete stappen en leg elke stap in twee zinnen uit.<|im_end|>\n<|im_start|>assistant\n')
(out/'prompt.txt').write_text(prompt)
args=['--offline','-m',models[0],'-ngl','99','-c','512','-b','128','-ub','128','-t','8','-s','61','--temp','0','--no-display-prompt','--simple-io','-no-cnv','--perf','-n','64','-p',prompt]
for mode in ('stock','phase4'):
    opt=mode=='phase4'
    tag='text-'+mode
    exe='./pascal-completion' if opt else str(Path(os.environ['B'])/'llama-completion')
    msg=run([exe,*args],tag,out/(tag+'.txt'),{'PASCAL_TABLE':str(out/'phase4.txt')} if opt else {})
    if opt:assert re.search(r'hits=[1-9]',msg),msg[-800:]
    metrics=[s for s in msg.splitlines() if 'eval time' in s or 'offloaded ' in s or 'P4 calls' in s]
    print(mode,*metrics,sep='\n',flush=True)
    (out/(tag+'-perf.txt')).write_text('\n'.join(metrics)+'\n')
a,b=[(out/('text-'+m+'.txt')).read_bytes() for m in ['stock','phase4']]
assert len(a)>60 and a==b,(a[:120],b[:120])
