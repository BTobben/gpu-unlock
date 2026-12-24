from pathlib import Path
src=Path('server31.cpp').read_text()
assert src.count('points31.h')==1
Path('server40core.cpp').write_text(src.replace('points31.h','points40.h'))
