// Generated from bitwise-eligible candidates only.
static void apply39(ggml_backend_cuda_context &ctx,ggml_tensor *dst,int d,int n){
    if(d==128 && n==16640)return decode39<15>(ctx,dst);
    if(d==128 && n==8448)return decode39<15>(ctx,dst);
    abort();
}
