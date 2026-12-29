// Trace the pinned llama.cpp graph; no replacement arithmetic kernels.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "ggml-backend.h"

#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct snapshot {
    std::vector<int64_t> shape;
    std::vector<float> values;
};

static std::map<std::string, snapshot> tensors;

static bool selected(const std::string & name) {
    for (const char * prefix : {"rmi_embedding", "rmi_embedding_norm-", "rmi_q-", "rmi_k-", "rmi_v-",
                               "rmi_attention-", "rmi_ffn_input-", "rmi_layer_output-", "result_embd",
                               // `gemma-embedding`: four norms per layer, a QK norm on
                               // each of Q and K, and no FFN bias.
                               "rmi_inp_scaled", "rmi_attn_norm-", "rmi_q_normed-", "rmi_k_normed-",
                               "rmi_attn_post_norm-", "rmi_sa_out-", "rmi_ffn_norm-", "rmi_ffn_output-",
                               "rmi_ffn_post_norm-", "rmi_l_out-", "rmi_result_norm", "rmi_dense_out"}) {
        if (name.rfind(prefix, 0) == 0) return true;
    }
    return false;
}

/// A captured checkpoint, or a report of what the graph actually produced.
///
/// `std::map::at` answers "no such key" and nothing else, which turns a
/// missing checkpoint into a bare abort: the reader cannot tell which
/// architecture branch the graph took, or whether the graph produced the
/// tensor under another name. The captured names are part of the answer.
static const snapshot & checkpoint(const std::string & name) {
    const auto found = tensors.find(name);
    if (found != tensors.end()) {
        return found->second;
    }
    std::string report = "missing checkpoint: " + name + "\ncaptured:";
    for (const auto & entry : tensors) {
        report += "\n  " + entry.first;
    }
    throw std::runtime_error(report);
}

static bool capture(ggml_tensor * t, bool ask, void *) {
    if (ask) {
        // The ask phase is the only place where the graph's node list is
        // visible: the capture phase only sees the nodes it asked for. A
        // missing checkpoint is otherwise unexplained, so the whole list goes
        // to the log when the caller asks for it.
        if (std::getenv("RMI_PARITY_TRACE_NODES")) {
            std::cerr << "[node] " << t->name << " [" << t->ne[0];
            for (int i = 1; i < GGML_MAX_DIMS && t->ne[i] > 1; ++i) std::cerr << "," << t->ne[i];
            std::cerr << "]\n";
        }
        return selected(t->name);
    }
    if (!selected(t->name)) return true;
    if (t->type != GGML_TYPE_F32) throw std::runtime_error("expected F32 checkpoint");
    std::vector<uint8_t> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    snapshot result;
    const std::string name = t->name;
    const int rank = (name == "result_embd_pooled" || name == "rmi_dense_out") ? 1 :
        (name.rfind("rmi_q-", 0) == 0 || name.rfind("rmi_k-", 0) == 0 ||
         name.rfind("rmi_v-", 0) == 0 || name.rfind("rmi_q_normed-", 0) == 0 ||
         name.rfind("rmi_k_normed-", 0) == 0) ? 3 : 2;
    for (int axis = rank - 1; axis >= 0; --axis) result.shape.push_back(t->ne[axis]);
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    float value;
                    std::memcpy(&value, bytes.data() + i3*t->nb[3] + i2*t->nb[2] + i1*t->nb[1] + i0*t->nb[0], 4);
                    result.values.push_back(value);
                }
    if (!tensors.emplace(name, std::move(result)).second)
        throw std::runtime_error("duplicate checkpoint: " + name);
    return true;
}

int main(int argc, char ** argv) {
    common_init();
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    params.embedding = true;
    params.warmup = false;
    params.cb_eval = capture;
    // The pooling type has to be the one the repository uses. It reads
    // `<arch>.pooling_type` from the GGUF (mean when the key is missing),
    // while llama.cpp's own default for a `bert` checkpoint without the key
    // is "none" -- and "none" makes `build_pooling` reuse the encoder's
    // output tensor, so the pooled node and `result_embd` are the same
    // tensor and only the last name survives. `--pooling` is not
    // registered for this example, so the harness passes the value through
    // the environment.
    if (const char * pooling = std::getenv("RMI_PARITY_POOLING")) {
        const std::string value = pooling;
        if (value == "none") {
            params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else if (value == "mean") {
            params.pooling_type = LLAMA_POOLING_TYPE_MEAN;
        } else if (value == "cls") {
            params.pooling_type = LLAMA_POOLING_TYPE_CLS;
        } else if (value == "last") {
            params.pooling_type = LLAMA_POOLING_TYPE_LAST;
        } else {
            throw std::runtime_error("unknown RMI_PARITY_POOLING: " + value);
        }
    }
    llama_backend_init();
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (!model || !ctx) return 1;
    const auto tokens = common_tokenize(llama_model_get_vocab(model), params.prompt, true, true);
    auto batch_tokens = tokens;
    if (llama_encode(ctx, llama_batch_get_one(batch_tokens.data(), batch_tokens.size()))) return 1;

    const char * path = std::getenv("RMI_PARITY_TRACE");
    if (!path) throw std::runtime_error("RMI_PARITY_TRACE is required");
    std::ofstream manifest(path);
    manifest << "{\"name\":\"embedding.tokens\",\"token_ids\":[";
    for (size_t i = 0; i < tokens.size(); ++i) manifest << (i ? "," : "") << tokens[i];
    manifest << "]}\n";
    std::map<std::string, int> occurrences;
    auto write = [&](const std::string & name, int layer, const snapshot & value) {
        const int occurrence = occurrences[name]++;
        const std::string binary_path = std::string(path) + "." + name + "." + std::to_string(occurrence) + ".f32";
        std::ofstream binary(binary_path, std::ios::binary);
        for (float f : value.values) {
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            const char bytes[] = {char(bits), char(bits >> 8), char(bits >> 16), char(bits >> 24)};
            binary.write(bytes, 4);
        }
        manifest << "{\"name\":\"" << name << "\",\"layer\":";
        if (layer < 0) manifest << "null"; else manifest << layer;
        manifest << ",\"shape\":[";
        for (size_t i = 0; i < value.shape.size(); ++i) manifest << (i ? "," : "") << value.shape[i];
        manifest << "],\"occurrence\":" << occurrence << ",\"binary_path\":\"" << binary_path << "\"}\n";
        if (!binary || !manifest) throw std::runtime_error("trace write failed");
    };
    // Canonical graph order, independent of the backend scheduler's node order.
    char arch_buf[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    const std::string arch = arch_buf;
    const int layers = llama_model_n_layer(model);
    if (arch == "gemma-embedding") {
        write("gemma.embedding", -1, checkpoint("rmi_inp_scaled"));
        for (int layer = 0; layer < layers; ++layer) {
            const std::string suffix = "-" + std::to_string(layer);
            for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
                     {"attn_norm", "rmi_attn_norm"}, {"q_norm", "rmi_q_normed"},
                     {"k_norm", "rmi_k_normed"}, {"q", "rmi_q"}, {"k", "rmi_k"}, {"v", "rmi_v"},
                     {"attention", "rmi_attention"}, {"attn_post_norm", "rmi_attn_post_norm"},
                     {"sa_out", "rmi_sa_out"}, {"ffn_norm", "rmi_ffn_norm"},
                     {"ffn_output", "rmi_ffn_output"}, {"ffn_post_norm", "rmi_ffn_post_norm"},
                     {"layer_output", "rmi_l_out"}})
                write("gemma." + pair.first, layer, checkpoint(pair.second + suffix));
        }
        write("gemma.result_norm", -1, checkpoint("rmi_result_norm"));
        write("embedding.pooled", -1, checkpoint("result_embd_pooled"));
        write("embedding.dense", -1, checkpoint("rmi_dense_out"));
    } else {
        write("bert.embedding", -1, checkpoint("rmi_embedding"));
        write("bert.embedding_norm", -1, checkpoint("rmi_embedding_norm-0"));
        for (int layer = 0; layer < layers; ++layer) {
            const std::string suffix = "-" + std::to_string(layer);
            for (const auto & pair : std::vector<std::pair<std::string, std::string>>{
                     {"q", "rmi_q"}, {"k", "rmi_k"}, {"v", "rmi_v"},
                     {"attention", "rmi_attention"}, {"ffn_input", "rmi_ffn_input"}})
                write("bert." + pair.first, layer, checkpoint(pair.second + suffix));
            write("bert.layer_output", layer,
                  checkpoint(layer == layers - 1 ? "result_embd" : "rmi_layer_output" + suffix));
        }
        write("embedding.pooled", -1, checkpoint("result_embd_pooled"));
    }
    const int width = llama_model_n_embd(model);
    snapshot normalized{{width}, std::vector<float>(width)};
    common_embd_normalize(llama_get_embeddings_seq(ctx, 0), normalized.values.data(), width, 2);
    write("embedding.final", -1, normalized);
    return 0;
}
