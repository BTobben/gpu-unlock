#pragma once
// Fixed sm_61 launches. See select22.py and the accompanying timing records.
template<int K> struct Launch22 { static constexpr int g=K>=192?1:2,u=2; static constexpr bool stream=true; };
template<> struct Launch22<10> { static constexpr int g=2,u=2; static constexpr bool stream=0; };
template<> struct Launch22<16> { static constexpr int g=2,u=2; static constexpr bool stream=0; };
template<> struct Launch22<80> { static constexpr int g=2,u=2; static constexpr bool stream=1; };
template<> struct Launch22<128> { static constexpr int g=2,u=2; static constexpr bool stream=1; };
template<> struct Launch22<288> { static constexpr int g=1,u=2; static constexpr bool stream=1; };
template<> struct Launch22<384> { static constexpr int g=1,u=2; static constexpr bool stream=1; };
template<int K>
static void launch_mat22(const unsigned char *w,const block_q8_1 *x,int pitch,float *out,int rows,cudaStream_t st){
    using T=Launch22<K>;
    if(rows%(4*T::g))abort();
    mat14<K,1,T::g,T::u,T::stream><<<rows/(4*T::g),dim3(32,2*T::g),0,st>>>(w,x,pitch,out,rows);
}
template<int K>
static void launch_head22(const void *w,const block_q8_1 *x,int pitch,float *out,int rows,cudaStream_t st){
    using T=Launch22<K>;
    if(rows%T::g)abort();
    head20<1,T::g,T::u,true,true,K><<<rows/T::g,dim3(32,2*T::g),0,st>>>((const block_q6_K*)w,x,pitch,out);
}
