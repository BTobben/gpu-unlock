"""Extend the audited FFN fusion to the unsplit, truncated prompt batches."""
from pathlib import Path
src=Path(__file__).resolve().parent
f=(src/'fuse26.cu').read_text()
a='t->ne[1]==N || t->ne[1]==4'
assert f.count(a)==2
f=f.replace(a,'t->ne[1]==N || t->ne[1]==49 || t->ne[1]==51 || t->ne[1]==108 || t->ne[1]==92 || (t->ne[1]>=36 && t->ne[1]<=76 && t->ne[1]%8==4) || t->ne[1]==4')
f=f.replace('int offset=R*(N-n);','if(f->ne[1]!=n)abort();\n    const int offset=0;')
f=f.replace('if(n!=N && n!=N-32 && n!=N-64)abort();','if(n!=49 && n!=51 && n!=124 && n!=108 && n!=92 && !(n>=36 && n<=76 && n%8==4))abort();')
Path('fuse40.cu').write_text(f)
a=(src/'attention28.cu').read_text()
assert a.count('n==32 || n==60 || n==92')==1
Path('attention40.cu').write_text(a.replace('n==32 || n==60 || n==92','n==49 || n==51 || n==108 || n==92 || n==124 || (n>=36 && n<=76 && n%8==4)'))
