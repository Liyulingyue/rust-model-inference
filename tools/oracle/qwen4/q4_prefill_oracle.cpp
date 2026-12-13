// Isolated CPU oracle A/B for the fixed 18-token Chinese prefill.
#include "llama.h"
#include "ggml-backend.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cstdlib>
static void check(bool ok, const char * thing) {
    if (!ok) { fprintf(stderr, "%s\n", thing); std::exit(2); }
}
static bool observe(ggml_tensor * t, bool ask, void * arg) {
    const char * name = ggml_get_name(t);
    if (!(strcmp(name,"hc_init")==0 || strcmp(name,"result_norm")==0 ||
          strncmp(name,"l_last-",7)==0 || strncmp(name,"linear_attn_out-",16)==0 ||
          strncmp(name,"attn_output-",12)==0 || strncmp(name,"ffn_out-",8)==0)) return !ask;
    if (ask) return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    bool hc = strcmp(name,"hc_init")==0 || strncmp(name,"l_last-",7)==0;
    size_t row = (hc ? t->ne[0] * t->ne[1] : t->ne[0]) * sizeof(float);
    auto n = ggml_nbytes(t); check(n >= row, "row layout");
    std::vector<char> data(row);
    ggml_backend_tensor_get(t,data.data(),n-row,row);
    auto file = *static_cast<std::string *>(arg)+"/"+name+".f32";
    FILE * f = fopen(file.c_str(),"wb"); check(f,"open trace");
    check(fwrite(data.data(),1,row,f)==row,"write trace"); check(fclose(f)==0,"close trace");
    return true;
}
int main(int argc, char ** argv) {
    check(argc==4,"args: MODEL OUT capture(0|1)");
    std::string out(argv[2]);
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0; mp.use_extra_bufts=false;
    auto *model=llama_model_load_from_file(argv[1],mp); check(model,"model");
    auto p=llama_context_default_params(); p.n_ctx=64; p.n_batch=p.n_ubatch=32; p.n_threads=p.n_threads_batch=8;
    p.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED; p.type_k=p.type_v=GGML_TYPE_F32; p.offload_kqv=false;
    if (strcmp(argv[3],"1")==0) {p.cb_eval=observe; p.cb_eval_user_data=&out;}
    auto *ctx=llama_init_from_model(model,p); check(ctx,"context");
    std::array<llama_token,18> prompt={248045,846,198,109266,3709,96220,113552,111522,1710,248046,198,248045,74455,198,248068,271,248069,271};
    auto *batch=llama_batch_ext_init(ctx); check(batch,"batch");
    for (size_t i=0;i<prompt.size();++i) {
        auto idx=llama_batch_ext_add_token(batch,0,prompt[i]); check(idx>=0,"token");
        llama_pos pos=i;
        check(llama_batch_ext_set_pos(batch,idx,&pos),"position");
        check(llama_batch_ext_set_output_logits(batch,idx,i+1==prompt.size()),"output");
    }
    check(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch)==0,"decode");
    const float * logits=llama_get_logits_ith(ctx,-1); check(logits,"logits");
    auto n=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto file=out+"/logits.f32"; FILE * f=fopen(file.c_str(),"wb"); check(f,"open logits");
    check(fwrite(logits,sizeof(float),n,f)==(size_t)n,"write logits"); check(fclose(f)==0,"close logits");
    unsigned best=0; for (int i=1;i<n;++i) if (logits[i]>logits[best]) best=i;
    printf("greedy %u %g\n",best,logits[best]);
    llama_batch_ext_free(batch); llama_free(ctx); llama_model_free(model);
}
