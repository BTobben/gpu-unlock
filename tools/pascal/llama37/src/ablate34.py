"""One module change per paired condition, only in the experimental benchmark."""
from profile34 import modules
def ablate(k,p):
    choices={'k4':('nomat','nograph','nostate','full'), 'llama1':('nomat','nograph','nowords','full')}
    assert p in choices[k]
    result=modules(k)
    if p=='nostate':
        # Keep the same bounded sampler and native checkpoints, no side snapshots.
        result[result.index('server31')]='common33'
    if p in ('nograph','nomat','nowords'):
        result.remove(dict(nograph='graphs',nomat='matrix34',nowords='words34')[p])
    return result
