// Diagnostic only: compile against the pinned llama.cpp and mtmd libraries.
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void need(bool ok, const char * label) { if (!ok) { fprintf(stderr,"failed: %s\n",label); std::exit(2); } }
static void dump(const std::string & path, const void * bytes, size_t n) {
    auto * f = fopen(path.c_str(), "wb"); need(f,"open dump");
    need(fwrite(bytes,1,n,f)==n,"write dump"); need(fclose(f)==0,"close dump");
}
struct capture { std::string dir; bool raw=false; size_t ple_calls=0; };
static bool observe(ggml_tensor * t, bool ask, void * ptr) {
    auto & c = *static_cast<capture *>(ptr);
    if (t->op == GGML_OP_GET_ROWS && t->src[0] && t->src[1] && strstr(t->src[0]->name,"per_layer_token_embd")) {
        if (ask) return true;
        auto *idx=t->src[1];
        std::vector<char> b(ggml_nbytes(idx));
        ggml_backend_tensor_get(idx,b.data(),0,b.size());
        const size_t call=c.ple_calls++;
        dump(c.dir+"/llama.ple."+std::to_string(call)+".i32",b.data(),b.size());
        printf("PLE %zu %zu\n",call,b.size()/4);
        return true;
    }
    for (int i=0;i<GGML_MAX_SRC;i++) {
        ggml_tensor *src=t->src[i];
        const bool pixel=!c.raw && src && !strcmp(src->name,"inp_raw");
        if (!pixel) continue;
        if (ask) return true;
        std::vector<char> b(ggml_nbytes(src));
        ggml_backend_tensor_get(src,b.data(),0,b.size());
        dump(c.dir+"/llama.pixels.chw.f32",b.data(),b.size());
        printf("PIXELS %lld %lld %lld %lld\n",(long long)src->ne[0],(long long)src->ne[1],(long long)src->ne[2],(long long)src->ne[3]);
        c.raw=true; return true;
    }
    return !ask;
}
int main(int argc, char **argv) {
    need(argc==6 || argc==7,"model mmproj image output-dir batch-size [image-embedding-f32]");
    capture cap{argv[4]};
    int batch_size = std::atoi(argv[5]);
    need(batch_size == 32 || batch_size == 64, "batch size must be 32 or 64");
    llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
    auto *m=llama_model_load_from_file(argv[1],mp); need(m,"model");
    auto vp=mtmd_context_params_default(); vp.use_gpu=false; vp.n_threads=6; vp.warmup=false;
    vp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; vp.cb_eval=observe; vp.cb_eval_user_data=&cap;
    auto *v=mtmd_init_from_file(argv[2],m,vp); need(v,"mmproj");
    auto bitmap=mtmd_helper_bitmap_init_from_file(v,argv[3],false,mtmd_helper_init_opt_default()); need(bitmap.bitmap,"bitmap");
    dump(cap.dir+"/llama.rgb.u8",mtmd_bitmap_get_data(bitmap.bitmap),mtmd_bitmap_get_n_bytes(bitmap.bitmap));
    char image_id[64]={}, eos_id[64]={};
    llama_model_meta_val_str(m,"qwen4exp.ple.image_token_id",image_id,sizeof image_id);
    llama_model_meta_val_str(m,"qwen4exp.ple.eos_token_id",eos_id,sizeof eos_id);
    int ple_id=atoi(image_id); if (!ple_id) ple_id=atoi(eos_id);
    printf("MEDIA RGB %ux%u marker=%s image_ple=%d eos_ple=%s\n",mtmd_bitmap_get_nx(bitmap.bitmap),mtmd_bitmap_get_ny(bitmap.bitmap),mtmd_get_marker(v),ple_id,eos_id);
    const std::string text=std::string("<|im_start|>user\n")+mtmd_get_marker(v)+"Name the two colors only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const mtmd_input_text input{text.data(), text.size(), false, true};
    const mtmd_bitmap * bitmaps[]={bitmap.bitmap};
    auto * chunks=mtmd_input_chunks_init();
    need(mtmd_tokenize(v,chunks,&input,bitmaps,1)==0,"tokenize");
    auto cp=llama_context_default_params(); cp.n_ctx=192; cp.n_batch=batch_size; cp.n_ubatch=batch_size;
    cp.n_threads=cp.n_threads_batch=6; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k=cp.type_v=GGML_TYPE_F32; cp.offload_kqv=false; cp.cb_eval=observe; cp.cb_eval_user_data=&cap;
    auto *ctx=llama_init_from_model(m,cp); need(ctx,"context");
    llama_pos p=0; auto nc=mtmd_input_chunks_size(chunks);
    for (size_t k=0;k<nc;k++) {
        auto * chunk=mtmd_input_chunks_get(chunks,k);
        const size_t n=mtmd_input_chunk_get_n_tokens(chunk);
        const auto np=mtmd_input_chunk_get_n_pos(chunk);
        if (mtmd_input_chunk_get_type(chunk)==MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt=0; auto ids=mtmd_input_chunk_get_tokens_text(chunk,&nt); need(nt==n,"text n");
            for (size_t i=0;i<n;i++) { const auto q=p+i; printf("ROW %d %zu %zu %zu 0\n",ids[i],q,q,q); }
            auto end=p; need(mtmd_helper_eval_chunk_single(v,ctx,chunk,p,0,batch_size,k+1==nc,&end)==0,"eval text"); need(end==p+np,"text pos"); p=end;
        } else {
            const auto * im=mtmd_input_chunk_get_tokens_image(chunk); need(im,"image chunk");
            std::vector<mtmd_decoder_pos> pos(n); mtmd_helper_image_get_decoder_pos(im,p,pos.data());
            for(auto q:pos) printf("ROW %d %u %u %u %u\n",ple_id,q.t,q.y,q.x,q.z);
            need(mtmd_encode_chunk(v,chunk)==0,"encode image");
            auto * e=mtmd_get_output_embd(v); int width=llama_model_n_embd_inp(m); need(e&&width,"image embed");
            const size_t elements = n * static_cast<size_t>(width);
            dump(cap.dir+"/llama.projector.f32",e,elements*sizeof(float));
            std::vector<float> injected;
            if (argc == 7) {
                injected.resize(elements);
                auto * input_file = fopen(argv[6], "rb"); need(input_file, "open injected image embedding");
                need(fread(injected.data(), sizeof(float), elements, input_file) == elements,
                     "read complete injected image embedding");
                need(fgetc(input_file) == EOF && !ferror(input_file), "exact injected image embedding size");
                need(fclose(input_file) == 0, "close injected image embedding");
                need(std::all_of(injected.begin(), injected.end(), [](float x) { return std::isfinite(x); }),
                     "finite injected image embedding");
                e = injected.data();
                dump(cap.dir+"/llama.decoder_image.f32",e,elements*sizeof(float));
                printf("IMAGE INPUT override %zu elements\n",elements);
            }
            auto end=p; need(mtmd_helper_decode_image_chunk(v,ctx,chunk,e,p,0,batch_size,&end,nullptr,nullptr)==0,"eval image"); need(end==p+np,"image pos"); p=end;
        }
    }
    const auto n_vocab=llama_vocab_n_tokens(llama_model_get_vocab(m));
    const int rust_prefix[]={760,1330};
    auto * b=llama_batch_ext_init(ctx);
    for (int s=0;s<3;s++) {
        const float *logits=llama_get_logits_ith(ctx,-1); need(logits,"logits");
        dump(cap.dir+"/llama.logits."+std::to_string(s)+".f32",logits,n_vocab*sizeof(float));
        printf("LOGITS %d vocab=%d argmax=%ld\n",s,n_vocab,std::max_element(logits,logits+n_vocab)-logits);
        if (s==2) break;
        llama_batch_ext_clear(b);
        auto idx=llama_batch_ext_add_token(b,0,rust_prefix[s]);
        need(idx>=0 && llama_batch_ext_set_pos(b,idx,&p) && llama_batch_ext_set_output_logits(b,idx,true),"decode batch");
        need(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)==0,"decode step"); ++p;
    }
    llama_batch_ext_free(b); mtmd_input_chunks_free(chunks); mtmd_bitmap_free(bitmap.bitmap);
    mtmd_free(v); llama_free(ctx); llama_model_free(m); llama_backend_free();
}
