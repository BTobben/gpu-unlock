#pragma once
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
// The primary context belongs to this process. No changes survive process exit.
static void schedule(){
  const char *profile=getenv("PASCAL_CPU_WAIT");
  if(!profile)return;
  unsigned target=!strcmp(profile,"spin")?CU_CTX_SCHED_SPIN:
                  !strcmp(profile,"block")?CU_CTX_SCHED_BLOCKING_SYNC:CU_CTX_SCHED_AUTO;
  CUdevice dev;unsigned flags;int active;
  if(cuInit(0)||cuDeviceGet(&dev,0)||cuDevicePrimaryCtxGetState(dev,&flags,&active)||active||
     cuDevicePrimaryCtxSetFlags(dev,(flags&~CU_CTX_SCHED_MASK)|target)||
     cuDevicePrimaryCtxGetState(dev,&flags,&active)||(flags&CU_CTX_SCHED_MASK)!=target)abort();
  fprintf(stderr,"CUDA wait=%s flags=%u\n",profile,flags);
}
