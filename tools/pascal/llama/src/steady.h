#pragma once
#include "gram.h"
// Keep the inexpensive two-column graph hot. Extend only when both the
// first prediction and its continuation have sufficiently strong evidence.
struct Steady:Gram {
    using Gram::Gram;
    void propose(const Vec &a,Vec &block,int k,double minimum=0,double extension=.47){
        Vec temp=a;double joint=1;
        for(int p=0;p<k;p++){
            auto m=match9(temp);
            int best=-1;double score=0;uint64_t key=1;
            for(int len=1;len<=3&&len<=int(temp.size());len++){
                key=key<<18|uint64_t(temp[temp.size()-len]);
                auto it=table.find(key);if(it==table.end())break;
                auto e=it->second;
                double prior=best==e.id?score:.02;
                double s=(e.count+4*prior)/(e.total+4);
                if(len==1||s>score||e.count>=4){score=s;best=e.id;}
            }
            bool fromHistory=false;
            if(m.length){
                int z=temp[m.start];
                double h=(double(m.votes)/m.total)*(m.length>=4?.9:m.length>=3?.7:m.length==2?.55:.20);
                if(z==best)score=1-(1-score)*(1-h);
                else if(h>score){best=z;score=h;fromHistory=true;}
            }
            if(best<0||(p==0 && score<minimum))break;
            joint*=score;
            if(p>0&&joint<(p==1?extension:std::max(.67,extension+.12)))break;
            if(p==0&&recent<.12&&score<.10)break;
            if(fromHistory)local++;else external++;
            temp.push_back(best);block.push_back(best);
        }
    }
};
