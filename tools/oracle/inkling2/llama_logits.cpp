// Build against the pinned llama.cpp (see README.md).
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <unordered_map>

struct Checkpoints {
    std::string path;
    std::unordered_map<std::string, int> occurrence;
};

static bool checkpoint(ggml_tensor * tensor, bool ask, void * data) {
    if (tensor->type != GGML_TYPE_F32) {
        return false;
    }
    auto & state = *static_cast<Checkpoints *>(data);
    const std::string name = tensor->name;
    const std::vector<std::string> prefixes = {
        "Qcur-", "Kcur-", "Vcur-", "Rcur-", "attn_out-", "ffn_out-", "l_out-", "result_norm",
    };
    const bool selected = std::any_of(prefixes.begin(), prefixes.end(), [&](const std::string & prefix) {
        return name.rfind(prefix, 0) == 0;
    });
    if (ask || !selected) {
        return selected;
    }
    std::vector<char> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    std::ofstream output(state.path + "." + name + "." + std::to_string(state.occurrence[name]++) + ".f32", std::ios::binary);
    output.write(bytes.data(), bytes.size());
    return static_cast<bool>(output);
}

int main(int argc, char ** argv) {
    if (argc != 7) {
        std::cerr << "usage: llama-logits model prompt-file output-prefix steps threads f16|f32\n";
        return 2;
    }
    const int steps = std::stoi(argv[4]);
    const int threads = std::stoi(argv[5]);
    const std::string kv_name = argv[6];
    if (steps < 0 || threads <= 0 || (kv_name != "f16" && kv_name != "f32")) {
        return 2;
    }
    const auto kv = kv_name == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;

    std::vector<llama_token> replay;
    if (const char * path = std::getenv("INKLING_LLAMA_REPLAY_IDS")) {
        std::ifstream input(path);
        replay.resize(steps);
        for (auto & id : replay) {
            if (!(input >> id) || id < 0) {
                std::cerr << "Expected one valid replay token ID per step\n";
                return 2;
            }
        }
        if (!input || !(input >> std::ws).eof()) {
            std::cerr << "Expected one valid replay token ID per step\n";
            return 2;
        }
    }

    std::ifstream prompt_file(argv[2]);
    if (!prompt_file) {
        return 2;
    }
    const std::string prompt((std::istreambuf_iterator<char>(prompt_file)), {});
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.vocab_only = steps == 0;
    mp.use_extra_bufts = std::getenv("INKLING_LLAMA_REPACK") != nullptr;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 1;
    }
    auto * vocab = llama_model_get_vocab(model);
    const int vocab_size = llama_vocab_n_tokens(vocab);
    if (!replay.empty() && *std::max_element(replay.begin(), replay.end()) >= vocab_size) {
        std::cerr << "Replay token ID outside the vocabulary\n";
        llama_model_free(model);
        llama_backend_free();
        return 2;
    }
    int size = -llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, false, true);
    if (size <= 0) {
        return 1;
    }
    std::vector<llama_token> ids(size);
    if (llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), size, false, true) != size) {
        return 1;
    }
    std::cout << "prompt";
    for (auto id : ids) {
        std::cout << ' ' << id;
    }
    std::cout << '\n';
    if (steps == 0) {
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    auto params = llama_context_default_params();
    params.n_ctx = std::max(1024u, static_cast<unsigned>(size) + steps);
    params.n_batch = std::max(128, size);
    params.n_ubatch = std::getenv("INKLING_LLAMA_BATCH") != nullptr ? 128 : 1;
    params.n_threads = params.n_threads_batch = threads;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = params.type_v = kv;
    Checkpoints checkpoints {argv[3], {}};
    if (std::getenv("INKLING_LLAMA_CHECKPOINTS") != nullptr) {
        params.cb_eval = checkpoint;
        params.cb_eval_user_data = &checkpoints;
    }
    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        return 1;
    }

    for (int step = 0; step < steps; ++step) {
        const auto start = std::chrono::steady_clock::now();
        if (llama_decode(ctx, llama_batch_get_one(ids.data(), ids.size())) != 0) {
            return 1;
        }
        auto * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            return 1;
        }
        std::ofstream output(std::string(argv[3]) + "." + std::to_string(step) + ".f32", std::ios::binary);
        output.write(reinterpret_cast<const char *>(logits), vocab_size * sizeof(float));
        if (!output) {
            return 1;
        }
        const auto next = std::max_element(logits, logits + vocab_size) - logits;
        const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "step " << step << ' ' << next << ' ' << seconds << '\n';
        if (replay.empty() && llama_vocab_is_eog(vocab, next)) {
            break;
        }
        ids.assign(1, replay.empty() ? next : replay[step]);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
