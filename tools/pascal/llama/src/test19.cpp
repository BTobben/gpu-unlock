#include <cassert>
#include <vector>
#include <cstdio>
using T=int;
using Vec=std::vector<T>;
#include "predict19.h"
int main(){
    assert(follow19({},1)<0);
    assert(follow19({1,2,3,7,9,1,2},3)==7);
    assert(follow19({1,2,3,7,9,1},2,3)==7);
    assert(follow19({1,2,3,7,9,1,2,3,8,4,1,2},3)<0);
    assert(follow19({1,2,3,7,9,2,3,7,4,2},3)==7);
    assert(follow19({1,2,3,7,9,1,2,3,8,9,1,2},3)==8);
    assert(follow19({1,2,3,151643,9,1,2},3)<0);
    assert(follow19({1,2,3,7,9,2},3)<0);
    puts("P19 suffix tests passed");
}
