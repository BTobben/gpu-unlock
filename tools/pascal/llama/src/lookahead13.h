#pragma once
// Vote once per previous occurrence of the last token. This computes the
// longest matching suffix in one scan, instead of scanning for each length.
inline Match suffix13(const Vec &a){
    Match best;
    const int n=a.size();
    std::vector<std::pair<T,int>> counts;
    for(int end=n-2;end>=0;--end){
        if(a[end]!=a.back())continue;
        int len=1;
        while(len<16 && end>=len && a[end-len]==a[n-1-len])len++;
        if(len<best.length)continue;
        if(len>best.length){best=Match{};best.length=len;counts.clear();}
        best.total++;
        const T candidate=a[end+1];
        auto it=std::find_if(counts.begin(),counts.end(),[&](auto &v){return v.first==candidate;});
        if(it==counts.end()){counts.emplace_back(candidate,0);it=counts.end()-1;}
        if(++it->second>best.votes){best.start=end+1;best.votes=it->second;}
    }
    return best;
}
inline void lookahead13(const Steady &g,Vec &a,Vec &out,int limit,double min1,double extension){
    double joint=1;
    for(int i=0;i<limit;i++){
        const auto m=suffix13(a);
        int id=-1;uint64_t key=1;double score=0.;
        for(int l=1;l<=3 && l<=int(a.size());l++){
            key=(key<<18)|uint64_t(a[a.size()-l]);
            auto it=g.table.find(key);if(it==g.table.end())break;
            auto e=it->second;
            const double prior=id==e.id?score:.02;
            const double estimate=(e.count+4*prior)/(e.total+4);
            if(l==1 || estimate>score || e.count>=4){score=estimate;id=e.id;}
        }
        if(m.length){
            const int z=a[m.start];
            const double history=double(m.votes)/m.total*(m.length>=4?.9:m.length>=3?.7:m.length==2?.55:.20);
            if(z==id)score=1-(1-score)*(1-history);
            else if(history>score){id=z;score=history;}
        }
        if(id<0 || (!i && (score<min1 || (g.recent<.12&&score<.10))))break;
        joint*=score;
        // A familiar long continuation can be checked in a single batch.
        if(i && joint<(i==1?extension:std::max(.52,extension+.12)))break;
        out.push_back(id);a.push_back(id);
    }
}
