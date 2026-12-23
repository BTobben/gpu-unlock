"""One definition for server and trials. Only the six pinned GGUFs are eligible."""
from profile34 import modules as old
import sys
KEYS=('lfm25','lfm3','q08','q25','k4','k5')
NEW=('q08','q25')
PREVIOUS=('k4','k5')
def profiles(k):
    if k in PREVIOUS:return ('stock','p35','p36')
    return ('stock','base' if k in NEW else 'p34','port','p36')
def modules(k,p):
    if k not in KEYS or p not in profiles(k) or p not in ('base','port','p36'):raise ValueError((k,p))
    if k=='q08':parts=['common33','bpe23','graphs']
    elif k=='q25':parts=old('q2')
    else:parts=old(k)
    if p!='base':
        i=parts.index('matrix34') if 'matrix34' in parts else parts.index('graphs')
        parts.insert(i,'port36' if p=='port' else 'matrix36')
    return parts
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(*sys.argv[1:])))
