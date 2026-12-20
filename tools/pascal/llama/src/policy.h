#pragma once
struct Match { int length=0, start=0, votes=0, total=0; };
// Look at previously observed continuations only. Prefer the longest suffix,
// then vote for its most common next token, breaking ties by recency.
Match match9(const Vec &a){
    int n=a.size();
    for(int len=std::min(n-1,16);len>=1;--len){
        Match m;
        std::vector<std::pair<T,int>> counts;
        for(int i=n-len-1;i>=0;--i){
            if(a[i+len-1]!=a.back() || !std::equal(a.end()-len,a.end(),a.begin()+i))continue;
            int k=i+len;m.total++;
            auto it=std::find_if(counts.begin(),counts.end(),[&](auto v){return v.first==a[k];});
            if(it==counts.end()){counts.emplace_back(a[k],0);it=counts.end()-1;}
            if(++it->second>m.votes){
                m.start=k;m.length=len;m.votes=it->second;
            }
        }
        if(m.length)return m;
    }
    return {};
}
