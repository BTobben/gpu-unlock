from measure import *
run('stream','cuda',['./bandwidth'],o/'driver/bandwidth.csv',limit=64)
args=['--offline','-m',gguf[0],'-ngl','99','-c','512','-b','128','-ub','128','-t','8','-s','61','--temp','0','--no-display-prompt','--simple-io','-no-cnv','--perf','-n','64','-p',(src/'prompt.txt').read_text()]
for w,program in [('cuda',B/'llama-completion'),('phase6','./phase6-completion'),('vulkan',V/'llama-completion')]:
    dst=o/'checks'/('text-'+w+'.txt')
    run('text-'+w,w,[program,*args],dst)
    assert len(dst.read_bytes())>60
    print(w,'same output:',dst.read_bytes()==(o/'checks/text-cuda.txt').read_bytes(),flush=True)
