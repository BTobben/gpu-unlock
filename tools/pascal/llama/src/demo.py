from measure import *
args=['./phase7-completion','--offline','-m',gguf[0],'-ngl','99','-c','16640','-fa','on','-b','128','-ub','128','-t','8','-s','61','--temp','0','--no-display-prompt','--simple-io','-no-cnv','--perf','-n','128','-p',(src/'prompt.txt').read_text()]
dst=o/'checks/demo.txt'
run('demo','phase7',args,dst,{'PASCAL_GQA_TABLE':str(o/'fast.txt')},limit=65,minfree=6400)
assert len(dst.read_bytes())>60
