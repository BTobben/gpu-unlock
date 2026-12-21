"""b13525, single-slot, exact model pins checked in weights.py."""
from profile34 import modules as base
import sys
def modules(key):
    if key not in ('k4','k5'):raise ValueError(key)
    parts=base(key)
    parts.insert(parts.index('matrix34'),'matrix35')
    return parts
if __name__=='__main__':print(':'.join('./'+x+'.so' for x in modules(sys.argv[1])))
