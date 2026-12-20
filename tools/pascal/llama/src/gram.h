#pragma once
#include <unordered_map>
// Table built solely from UD training sentences, never generated text.
// The short local history is per request. Counts in each index are immutable.
struct Gram {
    struct Entry {int id,count,total;};
    std::unordered_map<uint64_t,Entry> table;
    double recent=.35;
    int external=0,local=0;
    explicit Gram(const char* path){
        FILE *f=fopen(path,"rb");assert(f);uint64_t key;
        table.reserve(610000);
        while(fread(&key,8,1,f)){
            Entry e;assert(fread(&e,4,3,f)==3);
            assert(e.id>=0&&e.id<151643&&e.total>=e.count&&e.count>0);
            table.emplace(key,e);
        }
        assert(!ferror(f));fclose(f);assert(table.size()>100000);
    }
    void update(int accepted,int proposed){
        if(proposed)recent=.84*recent+.16*(accepted>0);
    }
};
