"""Generate one translation unit from b13525. The checked-out source stays unchanged."""
from pathlib import Path
src=Path('llama/src/llama-kv-cache.cpp').read_text()
needle='        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;'
assert src.count(needle)==1
src=src.replace(needle,'''        // F16 boundary and global layers. Every fourth middle layer is global.
        const char *profile12 = n_layer==28 ? getenv("PASCAL_KV12") : nullptr;
        const bool mixed12 = profile12 && !strcmp(profile12,"mixed");
        const bool middle12 = il>=4 && il<24 && il%4!=0;
        if(mixed12 && (type_k!=GGML_TYPE_F16 || type_v!=GGML_TYPE_F16 || n_layer!=28 || !has_v ||
                n_embd_k_gqa!=512 || n_embd_v_gqa!=512 || n_stream!=1 || kv_size!=16640))
            throw std::runtime_error("Invalid model or KV geometry for phase 12");
        ggml_type kt12 = mixed12 && middle12 ? GGML_TYPE_Q8_0 : type_k;
        ggml_type vt12 = mixed12 && middle12 ? GGML_TYPE_Q8_0 : type_v;
        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, kt12, n_embd_k_gqa, kv_size, n_stream) : nullptr;''')
assert src.count('ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa')==1
src=src.replace('ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa','ggml_new_tensor_3d(ctx, vt12, n_embd_v_gqa')
src=src.replace('        has_k && ggml_format_name(k,','''        if(profile12 && k && v) fprintf(stderr,"P12 allocate layer=%u K=%s V=%s bytes=%zu\\n",
                unsigned(il),ggml_type_name(k->type),ggml_type_name(v->type),ggml_nbytes(k)+ggml_nbytes(v));
        has_k && ggml_format_name(k,''')
src=src.replace('ggml_type_name(type_k), (float)memory_size_k','(getenv("PASCAL_KV12") && n_layer==28 && !strcmp(getenv("PASCAL_KV12"),"mixed")?"mixed":ggml_type_name(type_k)), (float)memory_size_k').replace('ggml_type_name(type_v), (float)memory_size_v','(getenv("PASCAL_KV12") && n_layer==28 && !strcmp(getenv("PASCAL_KV12"),"mixed")?"mixed":ggml_type_name(type_v)), (float)memory_size_v')
Path('kv12.cpp').write_text(src)
