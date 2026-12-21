#pragma once
namespace k36 {
inline Plan plan(bool five,int k,int r){
#ifdef PORT36
    if(five==0 && k==1024 && r==2048)return Plan{-1,invoke<0,4,1,2,4,1,-1>}; // full4
    if(five==0 && k==1024 && r==3584)return Plan{-1,invoke<0,4,1,2,4,1,-1>}; // full4
    if(five==0 && k==1024 && r==4096)return Plan{-1,invoke<0,4,1,4,2,1,-1>}; // full24
    if(five==0 && k==1024 && r==512)return Plan{-1,invoke<0,4,1,2,2,3,-1>}; // full2
    if(five==0 && k==2048 && r==1024)return Plan{-1,invoke<0,8,1,2,4,1,-1>}; // full4
    if(five==0 && k==2048 && r==2048)return Plan{-1,invoke<0,8,1,2,4,1,-1>}; // full4
    if(five==0 && k==2048 && r==512)return Plan{-1,invoke<0,8,2,1,4,1,-1>}; // full42
    if(five==0 && k==2048 && r==6144)return Plan{-1,invoke<0,8,1,2,4,1,-1>}; // full4
    if(five==0 && k==2048 && r==7680)return Plan{-1,invoke<0,8,1,2,2,3,-1>}; // full2
    if(five==0 && k==2048 && r==8192)return Plan{-1,invoke<0,8,1,2,4,1,-1>}; // full4
    if(five==0 && k==2560 && r==1024)return Plan{-1,invoke<0,10,1,2,2,3,-1>}; // full2
    if(five==0 && k==2560 && r==4096)return Plan{-1,invoke<0,10,1,2,2,3,-1>}; // full2
    if(five==0 && k==2560 && r==8192)return Plan{-1,invoke<0,10,1,2,2,3,-1>}; // full2
    if(five==0 && k==2560 && r==9216)return Plan{-1,invoke<0,10,1,2,4,1,-1>}; // full4
    if(five==0 && k==3584 && r==1024)return Plan{-1,invoke<0,14,1,2,2,3,-1>}; // full2
    if(five==0 && k==4096 && r==2560)return Plan{-1,invoke<0,16,1,2,2,3,-1>}; // full2
    if(five==0 && k==7680 && r==2048)return Plan{-1,invoke<0,30,1,2,4,1,-1>}; // full4
    if(five==0 && k==8192 && r==2048)return Plan{-1,invoke<0,32,1,2,4,1,-1>}; // full4
    if(five==0 && k==9216 && r==2560)return Plan{-1,invoke<0,36,1,4,2,1,-1>}; // full24
    if(five==1 && k==1024 && r==6144)return Plan{-1,invoke<1,4,1,2,2,3,-1>}; // full2
    if(five==1 && k==2048 && r==1024)return Plan{-1,invoke<1,8,2,1,4,1,-1>}; // full42
    if(five==1 && k==2048 && r==2048)return Plan{-1,invoke<1,8,1,2,2,3,-1>}; // full2
    if(five==1 && k==2048 && r==4096)return Plan{-1,invoke<1,8,1,2,2,3,-1>}; // full2
    if(five==1 && k==2048 && r==512)return Plan{-1,invoke<1,8,2,1,4,1,-1>}; // full42
    if(five==1 && k==2048 && r==6144)return Plan{-1,invoke<1,8,1,2,2,3,-1>}; // full2
    if(five==1 && k==2560 && r==1024)return Plan{-1,invoke<1,10,1,2,2,3,-1>}; // full2
    if(five==1 && k==2560 && r==4096)return Plan{-1,invoke<1,10,1,2,2,3,-1>}; // full2
    if(five==1 && k==2560 && r==8192)return Plan{-1,invoke<1,10,1,2,2,3,-1>}; // full2
    if(five==1 && k==2560 && r==9216)return Plan{-1,invoke<1,10,1,2,4,1,-1>}; // full4
    if(five==1 && k==4096 && r==2560)return Plan{-1,invoke<1,16,2,1,4,1,-1>}; // full42
    if(five==1 && k==6144 && r==2048)return Plan{-1,invoke<1,24,2,1,4,1,-1>}; // full42
    if(five==1 && k==9216 && r==2560)return Plan{-1,invoke<1,36,2,1,4,1,-1>}; // full42
#else
    if(five==0 && k==1024 && r==2048)return Plan{16,invoke<0,4,1,2,4,1,16>}; // m4
    if(five==0 && k==1024 && r==3584)return Plan{0,invoke<0,4,1,2,4,1,0>}; // raw4
    if(five==0 && k==1024 && r==4096)return Plan{0,invoke<0,4,1,2,4,1,0>}; // raw4
    if(five==0 && k==1024 && r==512)return Plan{0,invoke<0,4,1,2,4,1,0>}; // raw4
    if(five==0 && k==2048 && r==1024)return Plan{0,invoke<0,8,1,2,4,1,0>}; // raw4
    if(five==0 && k==2048 && r==2048)return Plan{0,invoke<0,8,1,2,4,1,0>}; // raw4
    if(five==0 && k==2048 && r==512)return Plan{0,invoke<0,8,2,1,4,1,0>}; // raw42
    if(five==0 && k==2048 && r==6144)return Plan{0,invoke<0,8,1,2,4,1,0>}; // raw4
    if(five==0 && k==2048 && r==7680)return Plan{0,invoke<0,8,1,2,4,1,0>}; // raw4
    if(five==0 && k==2048 && r==8192)return Plan{0,invoke<0,8,1,2,4,1,0>}; // raw4
    if(five==0 && k==2560 && r==1024)return Plan{16,invoke<0,10,1,2,4,1,16>}; // m4
    if(five==0 && k==2560 && r==4096)return Plan{0,invoke<0,10,1,2,4,1,0>}; // raw4
    if(five==0 && k==2560 && r==8192)return Plan{0,invoke<0,10,1,2,4,1,0>}; // raw4
    if(five==0 && k==2560 && r==9216)return Plan{0,invoke<0,10,1,2,4,1,0>}; // raw4
    if(five==0 && k==3584 && r==1024)return Plan{0,invoke<0,14,2,1,4,1,0>}; // raw42
    if(five==0 && k==4096 && r==2560)return Plan{0,invoke<0,16,2,1,4,1,0>}; // raw42
    if(five==0 && k==7680 && r==2048)return Plan{0,invoke<0,30,1,2,4,1,0>}; // raw4
    if(five==0 && k==8192 && r==2048)return Plan{0,invoke<0,32,1,2,4,1,0>}; // raw4
    if(five==0 && k==9216 && r==2560)return Plan{0,invoke<0,36,2,1,4,1,0>}; // raw42
    if(five==1 && k==2048 && r==1024)return Plan{16,invoke<1,8,2,1,4,1,16>}; // m42
    if(five==1 && k==2048 && r==2048)return Plan{16,invoke<1,8,1,2,4,1,16>}; // m4
    if(five==1 && k==2048 && r==4096)return Plan{0,invoke<1,8,1,2,4,1,0>}; // raw4
    if(five==1 && k==2048 && r==512)return Plan{16,invoke<1,8,1,4,2,1,16>}; // m24
    if(five==1 && k==2048 && r==6144)return Plan{0,invoke<1,8,1,2,4,1,0>}; // raw4
    if(five==1 && k==2560 && r==1024)return Plan{0,invoke<1,10,1,4,2,1,0>}; // raw24
    if(five==1 && k==2560 && r==4096)return Plan{0,invoke<1,10,1,2,4,1,0>}; // raw4
    if(five==1 && k==2560 && r==8192)return Plan{0,invoke<1,10,1,2,4,1,0>}; // raw4
    if(five==1 && k==2560 && r==9216)return Plan{16,invoke<1,10,2,1,4,1,16>}; // m42
    if(five==1 && k==4096 && r==2560)return Plan{16,invoke<1,16,2,1,4,1,16>}; // m42
    if(five==1 && k==6144 && r==2048)return Plan{0,invoke<1,24,1,2,4,1,0>}; // raw4
    if(five==1 && k==9216 && r==2560)return Plan{0,invoke<1,36,1,2,2,3,0>}; // raw2
#endif
    return Plan{0,nullptr};
}
}
