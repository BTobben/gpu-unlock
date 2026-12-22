"""One fixed Qwen3.5-4B model, with and without branch reuse."""
from profile39 import modules as previous
import sys
KEYS=('q4',)
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p39','core40','p40')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p in ('stock','p39'):return previous(k,p)
    change={'gdn31':'gdn40','attention31':'attention40','fuse31':'fuse40',
            'server31':'server40' if p=='p40' else 'server40core'}
    return [change.get(x,x) for x in previous(k,'p39')]
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
