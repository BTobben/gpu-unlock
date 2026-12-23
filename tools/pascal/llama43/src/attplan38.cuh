// Generated from bitwise-eligible candidates only.
static void apply38(ggml_backend_cuda_context &ctx,ggml_tensor *dst,int d,int n){
    if(d==128 && n==16640)return decode38<128,5,2>(ctx,dst);
    if(d==128 && n==8448)return decode38<128,5,2>(ctx,dst);
    if(d==256 && n==16640)return decode38<256,5,2>(ctx,dst);
    if(d==256 && n==8448)return decode38<256,2,2>(ctx,dst);
    abort();
}
