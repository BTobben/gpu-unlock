#include "driver.h"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int llama_bench(int, char **);
int main(int argc, char **argv) {
    schedule();
    if (argc != 3 || strcmp(argv[1],"quality")) return llama_bench(argc,argv);
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers=getenv("LAYERS")?atoi(getenv("LAYERS")):99;
    auto model = llama_model_load_from_file(argv[2],mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx=256; cp.n_ubatch=128;
    cp.n_batch=128;
    auto ctx = llama_init_from_model(model,cp);
    if (!ctx) return 2;
    const auto *vocab=llama_model_get_vocab(model);
    const int n=llama_vocab_n_tokens(vocab);
    const char *text =
        "Op een koude ochtend fietst Mira langs het kanaal. Ze telt de bruggen en schrijft "
        "hun namen op. Bij de derde brug ziet ze een reiger op de stenen staan. "
        "A computer can store a number as a sequence of bits. Each additional bit doubles "
        "the number of possible patterns. For example, eight bits can represent 256 values. "
        "Calculate the total: a box contains 12 red pencils and 9 blue pencils. "
        "If three pencils are removed, the number left is 18.\n"
        "def squares(n):\n    return [i*i for i in range(n)]\n";
    std::vector<llama_token> ids(480);
    int len=llama_tokenize(vocab,text,strlen(text),ids.data(),ids.size(),false,false);
    if (len<2 || len>480) return 3;
    printf("step,target,top1,nll,logits_hash\n");
    for (int i=0;i<std::min(48,len-1);++i) {
        auto batch=llama_batch_get_one(&ids[i],1);
        if (llama_decode(ctx,batch)) return 4;
        auto *z=llama_get_logits_ith(ctx,-1);
        if (!z) return 5;
        int top=std::max_element(z,z+n)-z;
        double total=0;
        uint64_t hash=14695981039346656037ull;
        for (int j=0;j<n;++j) {
            if (!std::isfinite(z[j])) return 6;
            total+=std::exp(double(z[j])-z[top]);
            uint32_t bits;
            memcpy(&bits,&z[j],4);
            hash=(hash^bits)*1099511628211ull;
        }
        printf("%d,%d,%d,%.12g,%016llx\n",i,ids[i+1],top,
               std::log(total)+z[top]-z[ids[i+1]],(unsigned long long)hash);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
