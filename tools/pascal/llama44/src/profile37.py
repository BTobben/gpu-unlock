"""One variant per exact model and quant. The old Q4_0 profiles are unchanged."""
from profile36 import modules as compact,KEYS as PREV
from profile34 import modules as legacy
import sys
KEYS=('lfm25','lfm3','q08','q25','q4','k4','k5','q7','q9')
def prior(k):
    if k in PREV:return 'p36'
    if k in ('q4','q9'):return 'p34'
    if k=='q7':return 'pack37'
    raise ValueError(k)
def profiles(k):return ('stock',prior(k),'p37')+(('lean37',) if k=='q4' else ())
def modules(k,p):
    if k not in KEYS or p not in profiles(k):raise ValueError((k,p))
    if p=='stock':return []
    if k=='q7':return ['pack37' if p=='pack37' else 'output37']
    parts=compact(k,'p36') if k in PREV else legacy(k)
    if p in ('p37','lean37'):
        parts=[lib for lib in parts if lib!='matrix34']
        if p=='lean37':parts=[lib for lib in parts if lib not in ('q4phase32','extra4')]
        parts.insert(0,'output37')
    return parts
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
