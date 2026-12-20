from measure import *
run('warm','cuda',['./spec-stock',gguf[0],'-','0','32',src/'prompt.txt'],o/'checks/warm.json')
