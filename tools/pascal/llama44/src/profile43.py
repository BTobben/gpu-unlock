"""Single-stream exact projection. Joint verification stays in the isolated benchmark."""
from profile42 import modules as previous
import sys
KEYS=('q4',)
def profiles(k):
    if k not in KEYS:raise ValueError(k)
    return ('stock','p41','p42','p43')
def modules(k,p):
    if p not in profiles(k):raise ValueError((k,p))
    if p!='p43':return previous(k,p)
    libs=previous(k,'p41')
    libs.insert(libs.index('output37'),'output43')
    return libs
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
