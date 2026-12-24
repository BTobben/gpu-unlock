"""One fixed Q4_0 model, with the two bandwidth changes isolated."""
from profile41 import modules as previous
import sys
KEYS=('q4',)
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p41','weights42','p42')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p in ('stock','p41'):return previous(k,p)
    libs=previous(k,'p41')
    libs.insert(libs.index('direct39'),'direct42')
    if p=='p42':libs[libs.index('decode32')]='decode42'
    return libs
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
