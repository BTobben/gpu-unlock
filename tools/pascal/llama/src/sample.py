"""Read-only NVML monitor. No control of clocks, fan or user processes."""
import time,os,ctypes as c,csv,sys
from pathlib import Path
lib=c.CDLL('libnvidia-ml.so.1')
h=c.c_void_p()
assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(h))==0
class RAM(c.Structure):_fields_=[(i,c.c_ulonglong) for i in ('total','free','used')]
class Util(c.Structure):_fields_=[(i,c.c_uint) for i in ('gpu','memory')]
def read(name,*a):
 v=c.c_uint()
 assert getattr(lib,'nvmlDeviceGet'+name)(h,*a,c.byref(v))==0
 return v.value
with (Path(os.environ['O'])/sys.argv[1]).open('w',buffering=1) as f:
 w=csv.writer(f);w.writerow(['local_time','elapsed','gpu_pct','memory_busy_pct','used_MiB','SM_MHz','memory_MHz','power_W','temp_C'])
 start=time.monotonic()
 while time.monotonic()-start<float(sys.argv[2]):
    r,u=RAM(),Util()
    assert lib.nvmlDeviceGetMemoryInfo(h,c.byref(r))==0 and lib.nvmlDeviceGetUtilizationRates(h,c.byref(u))==0
    w.writerow([time.strftime('%H:%M:%S'),round(time.monotonic()-start,3),u.gpu,u.memory,r.used//1048576,read('ClockInfo',1),read('ClockInfo',2),read('PowerUsage')/1000,read('Temperature',0)])
    time.sleep(.2)
lib.nvmlShutdown()
