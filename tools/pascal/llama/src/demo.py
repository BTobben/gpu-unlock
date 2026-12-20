from measure import *
run('demo-completion','phase8',['./phase8-completion','--offline','-m',gguf[0],'-ngl','99','-c','1024','-fa','on','-b','128','-ub','128','-t','8','-s','61','--temp','0','--no-display-prompt','--simple-io','-no-cnv','--perf','-n','128','-p',(src/'prompt.txt').read_text()],o/'checks/demo.txt',{'PASCAL_FUSE':'1','PASCAL_HEAD':'7'},limit=65)
