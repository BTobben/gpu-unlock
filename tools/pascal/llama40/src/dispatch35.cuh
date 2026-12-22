#pragma once
namespace k35 {
// Single-token winners from the sm_61 sweep. A complete row uses the
// upstream sequence of partial sums, even when one warp owns both halves.
template<bool Five,int K>
void launch(const void *w,const block_q8_1 *a,float *out,int rows,int pitch,cudaStream_t st){
    if constexpr(K==10){
        if(rows==9216 || (rows==8192 && !Five) || (rows==1024 && Five))
            return run<Five,K,1,1,2,4,true,1>(w,a,out,rows,pitch,st); // quad
        return run<Five,K,1,1,2,2,true,3>(w,a,out,rows,pitch,st); // pairu3
    }else if constexpr(Five){
        return run<Five,K,1,2,1,4,true,1>(w,a,out,rows,pitch,st); // quad2
    }else{
        return run<Five,K,1,1,4,2,true,1>(w,a,out,rows,pitch,st); // pair4
    }
}
void dispatch(bool five,int k,const void *w,const block_q8_1 *a,float *out,int rows,int pitch,cudaStream_t st){
#define WIDTH(B) case B*256: if(five)return launch<true,B>(w,a,out,rows,pitch,st);else return launch<false,B>(w,a,out,rows,pitch,st)
    switch(k){ WIDTH(10); WIDTH(16); WIDTH(36); default:abort(); }
#undef WIDTH
}
}
