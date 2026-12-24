// Compile against the llama.cpp revision in README.md.
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static void check(bool ok, const char * error) {
    if (!ok) {
        throw std::runtime_error(error);
    }
}

struct LayerTrace {
    std::string directory;
    std::map<std::string, size_t> occurrences;
};

static bool trace_layer(ggml_tensor * tensor, bool query, void * opaque) {
    auto & trace = *static_cast<LayerTrace *>(opaque);
    const std::string name = ggml_get_name(tensor);
    const auto dash = name.rfind('-');
    const auto layer = dash == std::string::npos ? std::string() : name.substr(dash + 1);
    const bool visual_block = name == "layer_out-0" || name == "layer_out-1"
                           || name == "layer_out-48" || name == "layer_out-49";
    const bool selected = name == "embd_norm" || name == "projected" || name.rfind("l_out-", 0) == 0
        || name == "after_posemb" || name == "encoder_out" || visual_block
        || ((name.rfind("attn_norm-", 0) == 0 || name.rfind("Qcur-", 0) == 0
             || name.rfind("attn_out-", 0) == 0 || name.rfind("attn_gated-", 0) == 0
             || name.rfind("ffn_norm-", 0) == 0 || name.rfind("ffn_gate-", 0) == 0
             || name.rfind("ffn_swiglu-", 0) == 0)
            && (layer == "0" || layer == "1" || layer == "2" || layer == "3" || layer == "4"));
    if (query) {
        return selected && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor);
    }
    auto occurrence = trace.occurrences[name]++;
    if (occurrence == 0 || name == "projected" || visual_block || name == "after_posemb" || name == "encoder_out") {
        std::vector<float> values(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, values.data(), 0, values.size() * sizeof(float));
        const auto suffix = occurrence == 0 ? std::string() : "." + std::to_string(occurrence);
        std::ofstream file(trace.directory + "/" + name + suffix + ".f32", std::ios::binary);
        file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
        return bool(file);
    }
    return true;
}

int main(int argc, char ** argv) try {
    if (argc != 8 && argc != 10) {
        std::cerr << "usage: logits MODEL PROMPT_FILE STEPS THREADS BATCH f32|f16 OUTPUT [MMPROJ MEDIA]\n";
        return 2;
    }
    const int steps = std::stoi(argv[3]);
    const int threads = std::stoi(argv[4]);
    const int batch = std::stoi(argv[5]);
    const std::string kv = argv[6];
    check(steps >= 0 && threads > 0 && batch > 0 && (kv == "f32" || kv == "f16"), "invalid oracle options");
    std::ifstream text(argv[2], std::ios::binary);
    check(bool(text), "cannot read prompt");
    const std::string prompt((std::istreambuf_iterator<char>(text)), {});
    llama_backend_init();
    auto model_params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr};
    model_params.devices = devices;
    model_params.n_gpu_layers = 0;
    if (std::getenv("MUSE_ORACLE_NO_REPACK")) {
        model_params.use_extra_bufts = false;
    }
    model_params.vocab_only = steps == 0;
    using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    auto model = Model(llama_model_load_from_file(argv[1], model_params), llama_model_free);
    check(bool(model), "cannot load oracle model");
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto vocab_size = llama_vocab_n_tokens(vocab);

    const auto tokenize = [&](bool add_special) {
        const auto size = -llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, add_special, true);
        check(size > 0, "prompt must tokenize to at least one ID");
        std::vector<llama_token> ids(size);
        check(llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), size, add_special, true) == size,
              "tokenization size changed");
        return ids;
    };

    auto ids = tokenize(true);
    std::cout << "prompt";
    for (auto id : ids) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
    if (steps == 0) {
        return 0;
    }

    auto params = llama_context_default_params();
    params.n_ctx = std::max(512, int(ids.size()) + steps + (argc == 10 ? 4096 : 0));
    params.n_batch = batch;
    params.n_ubatch = batch;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.type_k = params.type_v = kv == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
    params.offload_kqv = false;
    params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    LayerTrace trace;
    if (const char * directory = std::getenv("MUSE_ORACLE_TRACE_DIR")) {
        trace.directory = directory;
        params.cb_eval = trace_layer;
        params.cb_eval_user_data = &trace;
    }
    using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
    auto ctx = Context(llama_init_from_model(model.get(), params), llama_free);
    check(bool(ctx), "cannot create oracle context");
    const auto start = Clock::now();
    if (argc == 10) {
        auto mp = mtmd_context_params_default();
        mp.use_gpu = false;
        mp.n_threads = threads;
        mp.warmup = false;
        mp.image_max_tokens = 4096;
        mp.media_marker = prompt.find("<|video|>") != std::string::npos ? "<|video|>" : "<|patch|>";
        mp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        mp.cb_eval = params.cb_eval;
        mp.cb_eval_user_data = params.cb_eval_user_data;
        using Media = std::unique_ptr<mtmd_context, decltype(&mtmd_free)>;
        auto media = Media(mtmd_init_from_file(argv[8], model.get(), mp), mtmd_free);
        check(bool(media), "cannot load oracle projector");
        auto opts = mtmd_helper_init_opt_default();
        opts.video_params.no_soundtrack = true;
        const auto b = mtmd_helper_bitmap_init_from_file(media.get(), argv[9], false, opts);
        using Video = std::unique_ptr<mtmd_helper_video, decltype(&mtmd_helper_video_free)>;
        auto video = Video(b.video_ctx, mtmd_helper_video_free);
        using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
        auto bitmap = Bitmap(b.bitmap, mtmd_bitmap_free);
        check(bool(bitmap), "cannot decode oracle media");
        const mtmd_bitmap * bitmaps[] = {bitmap.get()};
        using Chunks = std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)>;
        auto chunks = Chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
        mtmd_input_text input{prompt.c_str(), prompt.size(), true, true};
        llama_pos n_past = 0;
        check(mtmd_tokenize(media.get(), chunks.get(), &input, bitmaps, 1) == 0, "oracle media tokenization failed");
        llama_token patch;
        check(llama_tokenize(vocab, "<|patch|>", 9, &patch, 1, false, true) == 1,
              "cannot tokenize vision patch marker");
        std::cout << "media_prompt";
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
            size_t n = 0;
            if (const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &n)) {
                for (size_t j = 0; j < n; ++j) {
                    std::cout << ' ' << tokens[j];
                }
            } else {
                for (size_t j = 0; j < mtmd_input_chunk_get_n_tokens(chunk); ++j) {
                    std::cout << ' ' << patch;
                }
            }
        }
        std::cout << '\n';
        check(mtmd_helper_eval_chunks(media.get(), ctx.get(), chunks.get(), 0, 0, batch, true, &n_past) == 0,
              "oracle media prefill failed");
        std::cout << "expanded " << n_past << '\n';
    } else {
        for (size_t off = 0; off < ids.size(); off += batch) {
            const int n = std::min<size_t>(batch, ids.size() - off);
            check(llama_decode(ctx.get(), llama_batch_get_one(ids.data() + off, n)) == 0,
                  "oracle text prefill failed");
        }
    }
    std::ofstream output(argv[7], std::ios::binary);
    check(bool(output), "cannot create oracle logit file");
    std::cout << "generated";
    for (int step = 0; step < steps; ++step) {
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        check(logits != nullptr, "oracle decoder did not return logits");
        output.write(reinterpret_cast<const char *>(logits), vocab_size * sizeof(float));
        auto id = static_cast<llama_token>(std::max_element(logits, logits + vocab_size) - logits);
        std::cout << ' ' << id;
        if (llama_vocab_is_eog(vocab, id) || step + 1 == steps) {
            break;
        }
        check(llama_decode(ctx.get(), llama_batch_get_one(&id, 1)) == 0, "oracle decode failed");
    }
    output.close();
    check(bool(output), "writing oracle logits failed");
    std::cout << "\nseconds " << std::setprecision(6) << std::chrono::duration<double>(Clock::now() - start).count() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
