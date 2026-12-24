"""Frozen, single-slot, Qwen3.5-4B on a GTX 1070. No diagnostic hooks."""
from profile43 import modules as previous
import sys
KEYS=('q4',)
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p41','p43','p44')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p!='p44':return previous(k,p)
    libs=previous(k,'p41')
    libs.insert(libs.index('output37'),'output44')
    return libs
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
