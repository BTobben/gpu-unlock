#pragma once
inline int tile41(int k,int r,int n){
    if(k==2560 && r==1024 && n==49)return 56;
    if(k==2560 && r==1024 && n==51)return 56;
    if(k==2560 && r==4096 && n==49)return 56;
    if(k==2560 && r==4096 && n==51)return 56;
    if(k==2560 && r==8192 && n==49)return 56;
    if(k==2560 && r==8192 && n==51)return 56;
    if(k==2560 && r==9216 && n==49)return 56;
    if(k==2560 && r==9216 && n==51)return 56;
    if(k==4096 && r==2560 && n==49)return 56;
    if(k==4096 && r==2560 && n==51)return 56;
    if(k==9216 && r==2560 && n==49)return 56;
    if(k==9216 && r==2560 && n==51)return 56;
    return 64;
}
