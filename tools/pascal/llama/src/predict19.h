#pragma once
// A request-local backoff predictor. Search only tokens already visible in p.
// Require unanimity at the longest matching suffix. Never reuse generated
// text, scores or KV from an earlier request.
static T follow19(const Vec &p,T last,T proposed=-1){
    const int n=int(p.size());
    auto at=[&](int i){return i<n?p[i]:(i==n?last:proposed);};
    int end=n+(proposed>=0),best=0,count=0;
    T id=-1;
    for(int i=n-1;i>=2;--i){
        if(p[i]!=at(end))continue;
        int len=1;
        while(len<8&&i>=len&&p[i-len]==at(end-len))++len;
        if(len<2||len<best)continue;
        T candidate=at(i+1);
        if(len>best){best=len;id=candidate;count=1;}
        else{if(id!=candidate)id=-1;++count;}
    }
    if(id<0||id>=151643||best<2)return -1;
    return best>=3||count>=2?id:-1;
}
