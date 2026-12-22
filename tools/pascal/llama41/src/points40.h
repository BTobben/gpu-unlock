#pragma once
// Keep at least 36 rows in the MMQ path. Include two cuts between the
// existing 72 and 80 positions. Only exact token-prefix matches qualify.
constexpr int points31[]={16,32,48,56,64,72,73,75,80,88};
constexpr int count31=sizeof(points31)/sizeof(points31[0]);
#ifdef __CUDACC__
static __device__ __forceinline__ int cut40(int i){
    constexpr int cuts[]={16,32,48,56,64,72,73,75,80,88};
    return cuts[i];
}
#endif
