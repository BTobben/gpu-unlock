// Pinned choices from the independent synthetic benchmark on sm_61.
// No repeatable win on the one- and four-query graphs. Leave those native.
constexpr int choose28(int len,int n){
    if(n==92)return 2;
    if(len==16384)return 3;
    return n==32?1:2;
}
