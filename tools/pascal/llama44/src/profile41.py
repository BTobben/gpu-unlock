"""Test four-column work separately from exact state and embedding reuse."""
from profile40 import modules as previous
import sys
KEYS=('q4',)
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p40','tail41','p41')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p in ('stock','p40'):return previous(k,p)
    libs=['direct41']+previous(k,'p40')
    if p=='p41':
        libs[:0]=['prompt41','mmq41']
        libs[libs.index('server40')]='server41'
    return libs
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
