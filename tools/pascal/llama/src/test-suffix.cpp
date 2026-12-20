#include <cassert>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <random>
#include <cstdio>
using T=int;
using Vec=std::vector<T>;
#include "policy.h"
#include "steady.h"
#include "lookahead13.h"
int main(){
    std::mt19937 rng(1301);
    int passes=0;
    for(int n=1;n<=512;n++)for(int k:{1,2,7,23,1009})for(int trial=0;trial<4;trial++){
        Vec a(n);for(int &x:a)x=rng()%k;
        if(trial && n>=2*trial*3)for(int j=0;j<trial*3;j++)a[n-trial*3+j]=a[j];
        auto b=match9(a),q=suffix13(a);
        if(b.start!=q.start||b.votes!=q.votes||b.total!=q.total||b.length!=q.length)return 1;
        passes++;
    }
    printf("identical suffix votes = %d\n",passes);
}
