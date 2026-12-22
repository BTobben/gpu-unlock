"""Extend the audited FFN fusion to the unsplit, truncated prompt batches."""
from pathlib import Path
src=Path(__file__).resolve().parent
f=(src/'fuse26.cu').read_text()
a='t->ne[1]==N || t->ne[1]==4'
assert f.count(a)==2
f=f.replace(a,'t->ne[1]==N || t->ne[1]==92 || t->ne[1]==60 || t->ne[1]==4')
f=f.replace('int offset=R*(N-n);','if(f->ne[1]!=n)abort();\n    const int offset=0;')
Path('fuse30.cu').write_text(f)
a=(src/'attention28.cu').read_text()
assert a.count('n==32 || n==60 || n==92')==1
Path('attention30.cu').write_text(a.replace('n==32 || n==60 || n==92','n==60 || n==92 || n==124'))
