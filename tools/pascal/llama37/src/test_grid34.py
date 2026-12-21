"""Regression: the old two-KV-head grid aliased or missed output tiles."""
from pathlib import Path
from itertools import product
import sys
if not __debug__:raise SystemExit('Run without -O')
def permutation(heads,group,splits):
    expected=set(product(range(heads),range(splits)))
    actual=set()
    for z,y in expected:
        i=y+(z%group)*splits
        actual.add((z//group*group+i%group,i//group))
    return actual==expected
for heads in (2,4):
    for splits in range(1,257):
        for group in (1,heads):assert permutation(heads,group,splits)
assert not permutation(2,4,16)
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    for key,n in [('32',4),('34',2)]:
        tile=(path/f'tile{key}.cuh').read_text()
        assert f'order28==8) ? {n} : 1;' in tile
        assert 'idx28=blockIdx.y+(blockIdx.z%group28)*gridDim.y;' in tile
        assert 'split28=idx28/group28;' in tile
        assert 'z28=blockIdx.z/group28*group28 + idx28%group28;' in tile
print('1024 grid permutations OK, old 2/4 mapping rejected')
