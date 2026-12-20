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
struct Policy {
    char algo;
    int by[4]={},ngram=0,model=0,skips=0,tries=0,hits=0,cool=0;
    double recent=.62;
    explicit Policy(char a):algo(a){}
    int width(const Match &m,int cap,bool tail=false)const{
        if(!m.length||cap<=0)return 0;
        if(m.length==1 && m.votes*2<=m.total)return 0;
        if(m.length==1 && m.total==1 && !tail && algo!='l')return 0;
        if(m.length>=5 || (m.length>=3&&m.votes>=2))return cap;
        if(m.length>=2 || (tail && m.votes*2>m.total))return std::min(cap,2);
        return 1;
    }
    void copy(const Vec &a,Vec &block,Match m,int count){
        int n=std::min<int>(count,a.size()-m.start);
        block.insert(block.end(),a.begin()+m.start,a.begin()+m.start+n);
        ngram+=n;
    }
    void observe(int accepted,bool drafted){
        if(!drafted)return;
        tries++;hits+=accepted>0;
        recent=.84*recent+.16*(accepted>0);
        if(tries>=7 && recent<.38){cool=6;recent=.52;}
    }
};
