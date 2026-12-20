"""One fixed 1 MiB candidate table from the previously frozen UD counts."""
import struct,hashlib,sys
from pathlib import Path
src=Path(__file__).parent
best=[0.0]*65536
data=bytearray(16*len(best))
for rec in (src/'index.sha256').read_text().splitlines():
    digest,name=rec.split()
    data_in=Path(name).read_bytes()
    assert hashlib.sha256(data_in).hexdigest()==digest
    for key,token,count,total in struct.iter_unpack('<Qiii',data_in):
        slot=((key*11400714819323198485)>>48)&65535
        score=count*count/(total+4)
        if score<=best[slot]:continue
        best[slot]=score
        struct.pack_into('<Qif',data,slot*16,key,token,(count+.1)/(total+3))
assert hashlib.sha256(data).hexdigest()=='7838eb832916f555954e6190ab30503c1d2327f60a71bbb1907183889a7ce1b7'
Path(sys.argv[1] if len(sys.argv)>1 else 'micro14.bin').write_bytes(data)
print(len(data),hashlib.sha256(data).hexdigest())
