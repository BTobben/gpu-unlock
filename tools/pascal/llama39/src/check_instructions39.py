"""Static check of the shipped sm_61 device code. Not a runtime instruction counter."""
from pathlib import Path
import subprocess,sys,hashlib,json
if not __debug__:raise SystemExit('Run without -O')
tool,lib=sys.argv[1:]
sass=subprocess.check_output([tool,'-sass',lib],text=True)
assert 'code for sm_61' in sass
counts={}
for section in sass.split('Function : ')[1:]:
    name=section.splitlines()[0].strip()
    if name.startswith(('_ZN3d396directI','_ZN3d386directI','_ZN5aux396directI','_ZN3k352mvI')):
        n=section.count('IDP.4A.S8.S8')
        assert n>0
        counts[name]=n
assert len(counts)>0
print(json.dumps(dict(binary_sha256=hashlib.sha256(Path(lib).read_bytes()).hexdigest(),
      architecture='sm_61',static_dp4a_instructions=counts),indent=2))
