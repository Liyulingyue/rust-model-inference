#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Clock = std::chrono::steady_clock;

static double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void log_info(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_INFO) {
        std::fputs(text, stderr);
    }
}

static void write_binary(const std::string & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char *>(data), size);
    if (!out) {
        throw std::runtime_error("Cannot write " + path);
    }
}

struct layer_trace {
    std::string prefix;
    bool stable_router_ties = false;
    int batch = 0;
    bool failed = false;
    const ggml_tensor * router_scores_tensor = nullptr;
    std::vector<float> router_scores;
};

// Diagnostic only. The CPU graph consumes a view of the full argsort output.
// Give it ascending IDs inside each equal-score run before it reads that view.
static void break_router_ties(ggml_tensor * tensor, const std::vector<float> & scores) {
    const size_t experts = tensor->ne[0];
    const size_t count = ggml_nelements(tensor);
    if (scores.size() != count || experts == 0) {
        throw std::runtime_error("Router scores and argsort have different shapes");
    }
    std::vector<int32_t> ids(count);
    ggml_backend_tensor_get(tensor, ids.data(), 0, ggml_nbytes(tensor));
    if (std::any_of(ids.begin(), ids.end(), [experts](int32_t id) { return id < 0 || size_t(id) >= experts; })) {
        throw std::runtime_error("Router argsort returned an invalid expert ID");
    }
    for (size_t offset = 0; offset < count; offset += experts) {
        for (size_t left = offset, end = offset + experts; left < end; ) {
            size_t right = left + 1;
            const float score = scores[offset + ids[left]];
            while (right < end && scores[offset + ids[right]] == score) {
                ++right;
            }
            if (right - left > 1) {
                std::sort(ids.begin() + left, ids.begin() + right);
            }
            left = right;
        }
    }
    ggml_backend_tensor_set(tensor, ids.data(), 0, ggml_nbytes(tensor));
}

static bool trace_hidden(ggml_tensor * tensor, bool ask, void * data) {
    auto & state = *static_cast<layer_trace *>(data);
    const std::string name(tensor->name);
    static constexpr std::string_view early_points[] = {
        "Qcur", "Kcur", "Vcur", "attn_norm", "Qcur_rope", "Kcur_rope", "attn_gate_proj",
        "attn_out", "attn_gate_sig", "attn_gated", "attn_o_proj", "ffn_inp", "ffn_norm", "ffn_out",
        "ffn_moe_logits", "ffn_moe_out", "ffn_shexp",
    };
    const auto suffix = name.rfind('-');
    const bool early_layer = suffix != std::string::npos && name.size() - suffix == 2 &&
        name.back() >= '0' && name.back() <= '2';
    const std::string_view point(name.data(), suffix == std::string::npos ? name.size() : suffix);
    // The argsort is contiguous. Its top-k view retains the full row stride.
    const bool expert_ids = tensor->type == GGML_TYPE_I32 && name.rfind("ffn_moe_argsort-", 0) == 0;
    const bool biased_scores = name.rfind("ffn_moe_probs_biased-", 0) == 0;
    const bool activations = tensor->type == GGML_TYPE_F32 &&
        (name.rfind("l_out-", 0) == 0 || name.rfind("ffn_moe_probs-", 0) == 0 || biased_scores ||
         (early_layer && std::find(std::begin(early_points), std::end(early_points), point) != std::end(early_points)));
    const bool selected = (expert_ids || activations) && ggml_is_contiguous(tensor) && ggml_nbytes(tensor) > 0;
    if (ask || !selected) {
        return selected;
    }
    try {
        if (state.stable_router_ties && expert_ids) {
            if (tensor->src[0] != state.router_scores_tensor) {
                throw std::runtime_error("Missing scores for router argsort");
            }
            break_router_ties(tensor, state.router_scores);
            state.router_scores_tensor = nullptr;
        }
        std::vector<char> bytes(ggml_nbytes(tensor));
        ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
        if (state.stable_router_ties && biased_scores) {
            state.router_scores_tensor = tensor;
            state.router_scores.resize(ggml_nelements(tensor));
            std::memcpy(state.router_scores.data(), bytes.data(), bytes.size());
        }
        const char * extension = expert_ids ? ".i32" : ".f32";
        write_binary(state.prefix + "." + std::to_string(state.batch) + "." + name + extension, bytes.data(), bytes.size());
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        state.failed = true;
        return false;
    }
    return true;
}

static common_json header(const char * path, bool full) {
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!gguf) {
        throw std::runtime_error("Cannot read MiniCPM5 GGUF header");
    }
    const auto type = gguf_find_key(gguf.get(), "general.file_type");
    if (type < 0 || gguf_get_kv_type(gguf.get(), type) != GGUF_TYPE_UINT32) {
        throw std::runtime_error("Expected a GGUF with a u32 general.file_type");
    }
    auto result = common_json::object({
        {"file_type", gguf_get_val_u32(gguf.get(), type)},
        {"version", gguf_get_version(gguf.get())},
        {"tensor_count", gguf_get_n_tensors(gguf.get())},
    });
    if (!full) {
        return result;
    }
    auto tensors = common_json::object();
    const auto size = std::filesystem::file_size(path);
    const auto data = gguf_get_data_offset(gguf.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); ++i) {
        const auto * name = gguf_get_tensor_name(gguf.get(), i);
        const auto * shape = gguf_get_tensor_ne(gguf.get(), i);
        const auto offset = gguf_get_tensor_offset(gguf.get(), i);
        const auto bytes = gguf_get_tensor_size(gguf.get(), i);
        if (data > size || offset > size - data || bytes > size - data - offset) {
            throw std::runtime_error(std::string("Truncated GGUF tensor ") + name);
        }
        int rank = GGML_MAX_DIMS;
        while (rank > 1 && shape[rank - 1] == 1) {
            --rank;
        }
        auto dims = common_json::array();
        for (int dim = 0; dim < rank; ++dim) {
            dims.push_back(shape[dim]);
        }
        tensors[name] = common_json::object({
            {"shape", dims}, {"type", ggml_type_name(gguf_get_tensor_type(gguf.get(), i))},
        });
    }
    result["tensors"] = std::move(tensors);
    return result;
}

int main(int argc, char ** argv) try {
    if (argc != 4) {
        std::cerr << "usage: minicpm5-llama-oracle MODEL REQUEST.json OUTPUT_PREFIX\n";
        return 2;
    }
    // Trace artifacts are little-endian F32 on the supported probe hosts.
    const uint32_t endian = 1;
    if (*reinterpret_cast<const unsigned char *>(&endian) != 1 || sizeof(float) != 4) {
        throw std::runtime_error("The probe needs a little-endian host with 32-bit float");
    }
    std::ifstream file(argv[2], std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot open request");
    }
    const common_json request = common_json::parse({std::istreambuf_iterator<char>(file), {}});
    const int steps = request.at("steps").get<int>();
    const int threads = request.at("threads").get<int>();
    const int batch_size = request.at("batch_size").get<int>();
    const int context = request.at("context").get<int>();
    const auto kv_name = request.at("kv").get<std::string>();
    const bool manifest = request.contains("manifest") && request.at("manifest").get<bool>();
    const std::string prefix(argv[3]);
    if (steps < 0 || threads < 1 || batch_size < 1 || context < 1 ||
        (kv_name != "f16" && kv_name != "f32")) {
        throw std::runtime_error("Invalid probe parameters");
    }

    llama_log_set(log_info, nullptr);
    llama_backend_init();
    struct backend_guard {
        ~backend_guard() { llama_backend_free(); }
    } backend;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.vocab_only = steps == 0;
    mp.use_extra_bufts = false;
    auto start = Clock::now();
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("Cannot load GGUF");
    }
    const auto load_ms = milliseconds(start);
    char arch[32] = {};
    llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch));
    if (std::string(arch) != "minicpm5_moe") {
        throw std::runtime_error("Expected minicpm5_moe GGUF");
    }
    const auto * vocab = llama_model_get_vocab(model.get());
    const auto n_vocab = llama_vocab_n_tokens(vocab);
    const auto bos = llama_vocab_bos(vocab);
    const auto eos = llama_vocab_eos(vocab);
    const auto add_bos = llama_vocab_get_add_bos(vocab);

    std::string prompt;
    std::string rendered;
    bool add_special = false;
    bool parse_special = false;
    if (request.contains("messages")) {
        auto templates = common_chat_templates_init(model.get(), "");
        common_chat_templates_inputs inputs;
        inputs.messages = common_chat_msgs_parse_oaicompat(request.at("messages"));
        inputs.enable_thinking = request.at("enable_thinking").get<bool>();
        prompt = common_chat_templates_apply(templates.get(), inputs).prompt.str();
        // The llama.cpp renderer strips the explicit BOS when it will be
        // inserted by tokenization. Save the full rendered bytes as well.
        rendered = (add_bos ? common_token_to_piece(vocab, bos, true) : "") + prompt;
        add_special = parse_special = true;
    } else {
        rendered = prompt = request.at("prompt").get<std::string>();
        add_special = request.contains("add_special") && request.at("add_special").get<bool>();
        parse_special = request.contains("parse_special") && request.at("parse_special").get<bool>();
    }
    const auto ids = common_tokenize(vocab, prompt, add_special, parse_special);
    if (ids.empty() || ids.size() + static_cast<size_t>(steps) > static_cast<size_t>(context)) {
        throw std::runtime_error("Prompt and generation do not fit the requested context");
    }
    std::vector<llama_token> replay;
    if (request.contains("replay")) {
        for (const auto & id : request.at("replay")) {
            const auto token = id.get<int>();
            if (token < 0 || token >= n_vocab) {
                throw std::runtime_error("Replay ID outside the vocabulary");
            }
            replay.push_back(token);
        }
        if (steps == 0 || replay.size() != static_cast<size_t>(steps - 1)) {
            throw std::runtime_error("Expected steps minus one teacher-forced IDs");
        }
    }

    common_json eog = common_json::array();
    for (llama_token id = 0; id < n_vocab; ++id) {
        if (llama_vocab_is_eog(vocab, id)) {
            eog.push_back(id);
        }
    }
    auto result = common_json::object({
        {"llama_commit", llama_commit()}, {"architecture", arch}, {"vocab_size", n_vocab},
        {"bos", bos}, {"eos", eos}, {"eog", eog}, {"add_bos", add_bos},
        {"rendered", rendered}, {"prompt_ids", ids}, {"model_load_ms", load_ms},
        {"teacher_forced", request.contains("replay")}, {"rows", common_json::array()},
    });
    if (request.contains("labels")) {
        auto label_ids = common_json::object();
        for (const auto & record : request.at("labels")) {
            const auto label = record.get<std::string>();
            const auto label_tokens = common_tokenize(vocab, label, false, false);
            if (label_tokens.size() != 1) {
                throw std::runtime_error("JEV label does not tokenize to one ordinary token: " + label);
            }
            label_ids[label] = label_tokens.front();
        }
        result["label_ids"] = std::move(label_ids);
    }
    if (steps == 0 || manifest) {
        const auto info = header(argv[1], manifest);
        result["file_type"] = info.at("file_type");
        if (manifest) {
            result["gguf"] = info;
        }
    } else {
        result["file_type"] = static_cast<int>(llama_model_ftype(model.get()));
    }
    if (steps == 0) {
        std::cout << result.dump() << '\n';
        return 0;
    }

    const bool dump_hidden = request.value("dump_hidden", false);
    const bool stable_router_ties = request.value("stable_router_ties", false);
    if (stable_router_ties && !dump_hidden) {
        throw std::runtime_error("Stable router ties require diagnostic tracing");
    }
    if (stable_router_ties) {
        result["router_tie_break"] = "expert_id";
    }
    layer_trace trace {prefix, stable_router_ties};
    auto cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = kv_name == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    if (dump_hidden) {
        cp.cb_eval = trace_hidden;
        cp.cb_eval_user_data = &trace;
    }
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("Cannot initialize llama.cpp context");
    }
    result["actual_context"] = llama_n_ctx(ctx.get());
    result["actual_batch_size"] = llama_n_batch(ctx.get());
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);

    int position = 0;
    auto evaluate = [&](const llama_token * tokens, size_t count, bool output) {
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < count; ++i) {
            const llama_pos pos = position++;
            const auto index = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch.get(), index, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), index, output && i + 1 == count)) {
                throw std::runtime_error("Cannot add token to llama.cpp batch");
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || trace.failed) {
            throw std::runtime_error("llama.cpp decode failed");
        }
        ++trace.batch;
    };

    llama_token next_input = LLAMA_TOKEN_NULL;
    for (int step = 0; step < steps; ++step) {
        start = Clock::now();
        if (step == 0) {
            for (size_t offset = 0; offset < ids.size(); offset += batch_size) {
                const auto n = std::min(static_cast<size_t>(batch_size), ids.size() - offset);
                evaluate(ids.data() + offset, n, offset + n == ids.size());
            }
        } else {
            evaluate(&next_input, 1, true);
        }
        const auto * logits = llama_get_logits_ith(ctx.get(), -1);
        const double eval_ms = milliseconds(start);
        if (!logits || !std::all_of(logits, logits + n_vocab, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("Missing or nonfinite llama.cpp logits");
        }
        const auto best = static_cast<llama_token>(std::max_element(logits, logits + n_vocab) - logits);
        const bool eog_best = llama_vocab_is_eog(vocab, best);
        write_binary(prefix + "." + std::to_string(step) + ".f32", logits, n_vocab * sizeof(float));
        result["rows"].push_back(common_json::object({
            {"step", step}, {"input_id", next_input}, {"position", position - 1},
            {"greedy_id", best}, {"eog", eog_best}, {"eval_ms", eval_ms},
        }));
        if (step + 1 == steps || (!request.contains("replay") && eog_best)) {
            break;
        }
        next_input = request.contains("replay") ? replay[step] : best;
    }
    std::cout << result.dump() << '\n';
    return 0;
} catch (const std::exception & error) {
    std::cerr << error.what() << '\n';
    return 1;
}
