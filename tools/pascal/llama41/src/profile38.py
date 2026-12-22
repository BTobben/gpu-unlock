"""Frozen ablations relative to Lean on 4B and p37 on 7B/9B."""
from profile37 import modules as previous
import sys
KEYS=('q4','q7','q9')
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p37','lean37','p38') if k=='q4' else ('stock','p37','mat38','att38','p38')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p in ('stock','p37','lean37'):return previous(k,p)
    libs=previous(k,'lean37' if k=='q4' else 'p37')
    if k!='q4' and p!='mat38':
        libs=[lib for lib in libs if lib!='decode32']
        libs.insert(0,'decode38')
    if p!='att38':libs.insert(0,'direct38')
    return libs
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
