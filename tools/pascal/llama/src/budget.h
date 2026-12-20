#pragma once
#include "gram.h"
// Penalise very rare continuations and compare the joint prefix score with
// the incremental cost of verifying one more position. No task-specific hints.
struct Budget:Gram {
    void propose(const Vec &a,Vec &block,int k){
        Vec temp=a;double joint=1;
        for(int p=0;p<k;p++){
            auto m=match9(temp);
            int best=-1;double score=0;uint64_t key=1;
            for(int len=1;len<=3&&len<=int(temp.size());len++){
                key=key<<18|uint64_t(temp[temp.size()-len]);
                auto it=table.find(key);if(it==table.end())break;
                auto e=it->second;
                double prior=best==e.id?score:.025;
                double s=(e.count+3*prior)/(e.total+3);
                if(len==1||s>score||e.count>=3){score=s;best=e.id;}
            }
            bool fromHistory=false;
            if(m.length){
                int z=temp[m.start];
                double h=(double(m.votes)/m.total)*(m.length>=4?.9:m.length>=3?.73:m.length==2?.54:.22);
                if(z==best){score=1-(1-score)*(1-h);}
                else if(h>score){best=z;score=h;fromHistory=true;}
            }
            // Conservative allowance for switching between different graph sizes.
            double limit=p==0?.095:p==1?.205:.37;
            if(recent<.18)limit*=1.35;
            joint*=score;
            if(best<0||joint<limit)break;
            if(fromHistory)local++;else external++;
            temp.push_back(best);block.push_back(best);
        }
    }
};
