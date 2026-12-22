"""Change only the relevant phase-38 module on each model."""
from profile38 import modules as previous
import sys
KEYS=('q4','q7')
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p37','p38','p39')+(('lean37',) if k=='q4' else ())
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p!='p39':return previous(k,p)
    change={'direct38':'direct39'} if k=='q4' else {'decode38':'decode39'}
    return [change.get(x,x) for x in previous(k,'p38')]
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
