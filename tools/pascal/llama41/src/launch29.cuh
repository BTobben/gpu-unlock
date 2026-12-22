#pragma once
// Fixed dispatch for the measured sm_61 model shapes. Preserve two
// independent sums on short rows and the existing launch on long rows.
template<int K> static void launch_mat29(const unsigned char *w,const block_q8_1 *x,
        int pitch,float *out,int rows,cudaStream_t st){
    if constexpr(K==288){
        launch_mat22<K>(w,x,pitch,out,rows,st);
    }else{
        constexpr int G=K==80?2:1;
        single29<K,1,G,2,true><<<rows/(4*G),dim3(32,G),0,st>>>(w,x,pitch,out,rows);
    }
}
template<int K> static void launch_four29(const unsigned char *w,const block_q8_1 *x,
        int pitch,float *out,int rows,cudaStream_t st){
    four29<K,4,1,K==80?2:1,true><<<rows/4,dim3(32,4),0,st>>>(w,x,pitch,out,rows);
}
static void pack_head29(const void *src,void *dst,int rows,cudaStream_t st){
    if(rows!=248320)abort();
    plane29<false><<<rows/4,240,0,st>>>((const uint4*)src,(uint4*)dst);
}
static void launch_head29(const void *w,const block_q8_1 *x,int pitch,float *out,
        int rows,cudaStream_t st){
    if(rows!=248320)abort();
    launch_head22<10>(w,x,pitch,out,rows,st);
}
