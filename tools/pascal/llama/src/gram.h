#pragma once
#include <unordered_map>
// Table built solely from UD training sentences, never generated text.
// The short local history is per request. Counts in nl.idx are immutable.
struct Gram {
    struct Entry {int id,count,total;};
    std::unordered_map<uint64_t,Entry> table;
    double recent=.35;
    int external=0,local=0;
    Gram(){
        FILE *f=fopen("nl.idx","rb");assert(f);uint64_t key;
        table.reserve(610000);
        while(fread(&key,8,1,f)){
            Entry e;assert(fread(&e,4,3,f)==3);
            assert(e.id>=0&&e.id<151643&&e.total>=e.count&&e.count>0);
            table.emplace(key,e);
        }
        assert(!ferror(f));fclose(f);assert(table.size()==605679);
    }
    void propose(const Vec &a,Vec &block,int k){
        Vec temp=a;
        for(int p=0;p<k;p++){
            auto m=match9(temp);
            int best=-1;double score=0;uint64_t key=1;
            for(int len=1;len<=3&&len<=int(temp.size());len++){
                key=key<<18|uint64_t(temp[temp.size()-len]);
                auto it=table.find(key);if(it==table.end())break;
                auto e=it->second;
                double prior=best==e.id?score:.04;
                double s=(e.count+2*prior)/(e.total+2);
                // A rare suffix gets some support from the shorter one.
                if(s>=score*.85 || e.total>=5){score=s;best=e.id;}
            }
            bool fromHistory=false;
            if(m.length){
                int z=temp[m.start];
                double h=(double(m.votes)/m.total)*(m.length>=4?.92:m.length>=3?.71:m.length==2?.48:.175);
                if(z==best){score=1-(1-score)*(1-h);}
                else if(h>score){best=z;score=h;fromHistory=true;}
            }
            double minscore=p==0?.115:p==1?.36:.61;
            if(recent<.17)minscore+=.09;
            if(best<0||score<minscore)break;
            if(fromHistory)local++;else external++;
            temp.push_back(best);block.push_back(best);
        }
    }
    void update(int accepted,int proposed){
        if(proposed)recent=.84*recent+.16*(accepted>0);
    }
};
