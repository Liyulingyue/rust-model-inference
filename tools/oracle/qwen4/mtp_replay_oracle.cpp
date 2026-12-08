// CPU-only direct replay of a Qwen4 MTP draft from exact Rust hidden carries.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) { fprintf(stderr, "probe: %s\n", what); std::exit(2); }
}
static void save(const std::string & path, const float * values, size_t n) {
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char *>(values), n * sizeof(float));
    check(file.good(), "write trace");
}
struct capture { std::string dir, tag; int hnorm = 0, proj = 0; };
static bool observe(ggml_tensor * t, bool ask, void * ptr) {
    auto & c = *static_cast<capture *>(ptr);
    const char * name = ggml_get_name(t);
    bool h = strncmp(name, "mtp_hnorm", 9) == 0;
    bool p = strncmp(name, "mtp_eh_proj", 11) == 0;
    bool e = strncmp(name, "mtp_enorm", 9) == 0;
    if (c.tag.empty() || (!h && !p && !e)) return !ask;
    if (ask) return true;
    fprintf(stderr,"capture %s %s type=%s shape=%lld,%lld,%lld,%lld\n",c.tag.c_str(), name,
        ggml_type_name(t->type),(long long)t->ne[0],(long long)t->ne[1],(long long)t->ne[2],(long long)t->ne[3]);
    check(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == 2048 && t->ne[1] == 4 && t->ne[2] == 1, "unexpected callback shape/type");
    std::vector<float> x(ggml_nelements(t));
    ggml_backend_tensor_get(t, x.data(), 0, ggml_nbytes(t));
    save(c.dir+"/"+c.tag+(h ? ".hnorm" : p ? ".eh_proj" : ".enorm")+".f32", x.data(), x.size());
    if (h) c.hnorm++;
    if (p) c.proj++;
    return true;
}
static llama_context_params params() {
    auto p = llama_context_default_params();
    p.n_ctx = 64; p.n_batch = p.n_ubatch = 32;
    p.n_threads = p.n_threads_batch = 6;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    p.type_k = p.type_v = GGML_TYPE_F32; p.offload_kqv = false;
    return p;
}
static void add(llama_batch_ext * batch, llama_token token, llama_pos pos,
                const float * h, size_t width, bool output) {
    int idx = llama_batch_ext_add_token(batch, 0, token);
    check(idx >= 0,"add token");
    check(llama_batch_ext_set_pos(batch, idx, &pos),"set text position");
    if (h) check(llama_batch_ext_set_embd_state(batch, idx, llama_embd{h, 1, width}),"set MTP state");
    check(llama_batch_ext_set_output_logits(batch, idx, output),"set output");
}
static void step(llama_context * ctx, llama_batch_ext * batch) {
    auto rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) fprintf(stderr, "llama_process rc=%d\n", rc);
    check(rc == 0, "decode");
}
int main(int argc, char ** argv) {
    check(argc >= 5, "usage: probe MODEL DIR PROMPT_TOKENS REPLAY_ROWS [no-repack]");
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mtp = true; mp.use_extra_bufts = argc == 5;
    auto * model = llama_model_load_from_file(argv[1], mp);
    check(model, "load actual checkpoint with load_mtp=true");
    auto width = size_t(llama_model_n_embd_out(model));
    auto vocab = size_t(llama_vocab_n_tokens(llama_model_get_vocab(model)));
    check(width == 8192 && vocab == 248320, "model dims");
    std::ifstream prompt(argv[3]);
    std::vector<llama_token> tokens;
    for (llama_token t; prompt >> t;) tokens.push_back(t);
    check(tokens.size() < 32, "prompt is bounded");
    capture c{argv[2],""};
    std::vector<float> hidden((tokens.size()+1) * width, 0);
    if (const auto * prefix = getenv("QWEN4_REPLAY_PREFIX")) {
        for (size_t i = 0; i <= tokens.size(); ++i) {
            char name[50]; snprintf(name,sizeof(name),"/in%02zu.h.f32",i);
            std::ifstream file(std::string(prefix)+name, std::ios::binary);
            check(bool(file.read(reinterpret_cast<char *>(hidden.data()+i*width),width*sizeof(float))) && file.peek()==EOF,"read exact Rust prefix carry");
        }
    } else if (!tokens.empty()) {
        auto * target = llama_init_from_model(model, params());
        check(target,"target ctx");
        llama_set_embeddings_nextn(target, true, false);
        auto * b = llama_batch_ext_init(target);
        for (size_t i = 0; i < tokens.size(); ++i) add(b, tokens[i], i, nullptr, 0, i+1 == tokens.size());
        step(target, b);
        auto * h = llama_get_embeddings_nextn(target);
        check(h,"read unmasked target carry");
        memcpy(hidden.data()+width, h, tokens.size()*width*sizeof(float));
        save(c.dir+"/oracle-target-prefill-carries.f32", h, tokens.size()*width);
        llama_batch_ext_free(b); llama_free(target);
    }
    auto p = params(); p.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    p.cb_eval = observe; p.cb_eval_user_data = &c;
    auto * draft = llama_init_from_model(model, p);
    check(draft,"MTP ctx");
    llama_set_embeddings_nextn(draft, true, true);
    auto * b = llama_batch_ext_init(draft);
    for (size_t i = 0; i < tokens.size(); ++i) {
        llama_batch_ext_clear(b);
        add(b, tokens[i], i, hidden.data() + i*width, width, false);
        step(draft,b);
    }
    std::ifstream rows(argv[4]);
    std::string tag, state;
    int calls = 0;
    for (llama_pos pos; rows >> c.tag >> pos;) {
        llama_token tok;
        check(bool(rows >> tok >> state),"replay row format");
        std::vector<float> v(width);
        if (state == "target") {
            check(size_t(pos) <= tokens.size(), "native target state position");
            memcpy(v.data(),hidden.data()+size_t(pos)*width,width*sizeof(float));
        } else {
            std::ifstream file(state, std::ios::binary);
            check(bool(file.read(reinterpret_cast<char *>(v.data()),v.size()*sizeof(float))) && file.peek()==EOF,"read exact float carry");
        }
        c.hnorm = c.proj = 0;
        llama_batch_ext_clear(b);
        add(b, tok, pos, v.data(), width, true);
        step(draft,b);
        check(c.hnorm == 1 && c.proj == 1,"both public callback stages expected once");
        auto * h = llama_get_embeddings_nextn_ith(draft, -1);
        auto * logits = llama_get_logits_ith(draft,-1);
        check(h && logits,"draft outputs");
        save(c.dir+"/"+c.tag+".h_nextn.f32",h,width);
        save(c.dir+"/"+c.tag+".logits.f32",logits,vocab);
        printf("replay=%s pos=%d token=%d hnorm=%d eh_proj=%d\n",c.tag.c_str(),pos,tok,c.hnorm,c.proj);
        ++calls;
    }
    check(calls > 0,"missing rows");
    llama_batch_ext_free(b); llama_free(draft); llama_model_free(model); llama_backend_free();
}
