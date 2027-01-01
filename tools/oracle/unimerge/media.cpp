// First-token CPU reference for the fixed image or four-frame video in verify.py.
#include "llama.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    const bool jev = argc == 6 && std::string(argv[5]) == "--jev";
    if (argc != 4 && argc != 5 && !jev) return 2; // MODEL PROJECTOR OUTPUT [VIDEO_RGB [--jev]]
    const bool video = argc >= 5;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    auto vp = mtmd_context_params_default();
    vp.use_gpu = vp.warmup = false;
    vp.n_threads = 8;
    vp.image_min_tokens = video ? 4 : 64;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
        mtmd_init_from_file(argv[2], model.get(), vp), mtmd_free);
    if (!ctx || !vision) return 1;
    const int side = video ? 96 : 64;
    std::vector<unsigned char> pixels(side * side * 3);
    std::ifstream clip;
    if (video) clip.open(argv[4], std::ios::binary);
    std::vector<std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>> owned;
    std::vector<const mtmd_bitmap *> frames;
    std::string prompt;
    if (jev) {
        prompt = "<|im_start|>system\nAnswer the question using the supplied context and candidate answers. "
                 "Select the single best answer. Reply with only its letter label.<|im_end|>\n";
    }
    prompt += "<|im_start|>user\n";
    for (int i = 0; i < (video ? 4 : 1); ++i) {
        if (video) {
            if (!clip.read(reinterpret_cast<char *>(pixels.data()), pixels.size())) return 1;
            if (i % 2 == 0) prompt += i == 0 ? "<0.2 seconds>" : "<1.2 seconds>";
        } else {
            for (size_t j = 0; j < pixels.size(); j += 3) pixels[j] = 255;
        }
        prompt += mtmd_default_marker();
        auto *frame = mtmd_bitmap_init(side, side, pixels.data());
        if (!frame) return 1;
        mtmd_bitmap_set_mergeable(frame, video);
        owned.emplace_back(frame, mtmd_bitmap_free);
        frames.push_back(frame);
    }
    if (jev) {
        prompt += R"({"context": "Watch the clip.", "question": "What color appears last?", "candidates": {"A": "Red","B": "Blue"}})";
    } else {
        prompt += video ? "What color appears last? Answer with one word."
                        : "What color is the image? Answer with one word.";
    }
    prompt += "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    if (mtmd_tokenize(vision.get(), chunks.get(), &text, frames.data(), frames.size())) return 1;
    std::cout << "{\"chunks\":[";
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        auto *chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (i) std::cout << ',';
        std::cout << "{\"count\":" << mtmd_input_chunk_get_n_tokens(chunk) << ",\"text\":[";
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const auto *ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            for (size_t j = 0; j < n; ++j) std::cout << (j ? "," : "") << ids[j];
        }
        std::cout << "]}";
    }
    llama_pos end = 0;
    if (mtmd_helper_eval_chunks(vision.get(), ctx.get(), chunks.get(), 0, 0, 64, true, &end)) return 1;
    const auto n = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const float *logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits || n != 248320) return 1;
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char *>(logits), n * sizeof(float));
    std::cout << "],\"top1\":" << std::max_element(logits, logits + n) - logits << "}\n";
    return out ? 0 : 1;
}
