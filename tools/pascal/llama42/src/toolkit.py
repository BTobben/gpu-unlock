import os,json,hashlib,subprocess,zipfile
def fetch(url,sha):
 subprocess.run(['curl','-fsSL','--retry','2','-o','part',url],check=True)
 if hashlib.file_digest(open('part','rb'),'sha256').hexdigest()!=sha: raise ValueError('checksum mismatch')
os.makedirs('cuda',exist_ok=False)
if os.path.exists('part'): raise FileExistsError('part')
assets=[
  [
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz",
    "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"
  ],
  [
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz",
    "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"
  ],
  [
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz",
    "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"
  ],
  [
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cuobjdump/linux-x86_64/cuda_cuobjdump-linux-x86_64-12.8.90-archive.tar.xz",
    "dbf41355a0f7a8aa491c1839a6c6ff8df02cdb6c6eefd66360543616c1b4980f"
  ],
  [
    "https://developer.download.nvidia.com/compute/cuda/redist/cuda_nvdisasm/linux-x86_64/cuda_nvdisasm-linux-x86_64-12.8.90-archive.tar.xz",
    "8ac63f4079c47707ec958af3a97ceeb18194e16827a2766058f5872f6c3412ae"
  ],
  [
    "https://conda.anaconda.org/nvidia/linux-64/libcublas-dev-12.8.4.1-0.conda",
    "bd10eca0ca52067165cf9f79fc412165a8c6a5e4d9e0f2f4112456bcca010fc9"
  ]
]
for url,sha in assets[:-1]:
 fetch(url,sha)
 subprocess.run(['tar','-xJf','part','-C','cuda','--strip-components=1'],check=True)
fetch(*assets[-1])
with zipfile.ZipFile('part') as z:
 subprocess.run(['tar','--zstd','-xf','-','-C','cuda','--wildcards','*include/*.h'],input=z.read(next(n for n in z.namelist() if n.startswith('pkg-'))),check=True)
os.unlink('part')
