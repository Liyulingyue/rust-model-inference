// Same-weight greedy control/token oracle. Microphone rows come from audio.py.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 4 || argc > 6 ||
      (argc > 4 && std::string(argv[2]) == "--speech")) {
    std::cerr << "usage: duplex language.gguf (microphone.f32 bad_ids.txt "
                 "[reference.f32|- [image.f32]] | "
                 "--speech hidden.f32)\n";
    return 1;
  }
  llama_backend_init();
  auto params = llama_model_default_params();
  params.n_gpu_layers = 0;
  auto *model = llama_model_load_from_file(argv[1], params);
  if (!model || llama_model_n_embd(model) != 4096)
    return 2;
  const auto *vocab = llama_model_get_vocab(model);
  const int n = llama_vocab_n_tokens(vocab);
  auto conf = llama_context_default_params();
  conf.n_ctx = 1024;
  conf.n_threads = conf.n_threads_batch = 8;
  conf.type_k = conf.type_v = GGML_TYPE_F32;
  bool speech = std::string(argv[2]) == "--speech";
  if (speech) {
    conf.embeddings = true;
    conf.pooling_type = LLAMA_POOLING_TYPE_NONE;
  }
  auto start_time = std::chrono::steady_clock::now();
  auto *ctx = llama_init_from_model(model, conf);
  if (!ctx)
    return 3;
  if (speech) {
    llama_set_embeddings(ctx, true);
    // Tokenize the spoken span separately just as a caller supplying text does.
    std::vector<llama_token> tokens;
    auto append = [&](std::string s, bool special) {
      llama_token ids[64];
      int size =
          llama_tokenize(vocab, s.data(), s.size(), ids, 64, false, special);
      if (size <= 0)
        std::exit(10);
      tokens.insert(tokens.end(), ids, ids + size);
    };
    append("<|im_start|>user\n请朗读以下内容。 ", true);
    append("Hello, world!", false);
    append(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>",
        true);
    int start = tokens.size();
    append("Hello, world!", false);
    for (auto id : tokens)
      std::cout << id << ' ';
    std::cout << '\n';
    auto batch = llama_batch_get_one(tokens.data(), tokens.size());
    std::vector<int8_t> outputs(tokens.size(), 1);
    batch.logits = outputs.data();
    if (llama_decode(ctx, batch))
      return 11;
    auto elapsed = std::chrono::steady_clock::now() - start_time;
    std::cerr << "conditioning seconds "
              << std::chrono::duration<double>(elapsed).count() << '\n';
    std::ofstream out(argv[3], std::ios::binary);
    for (int i = start; i < batch.n_tokens; ++i) {
      const auto *row = llama_get_embeddings_ith(ctx, i);
      if (!row ||
          !out.write(reinterpret_cast<const char *>(row), 4096 * sizeof(float)))
        return 12;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
  }
  auto push = [ctx](int token) {
    if (llama_decode(ctx, llama_batch_get_one(&token, 1)))
      std::exit(4);
  };
  auto attach = [ctx](const char *file, bool image) {
    constexpr int row = 4096 * sizeof(float);
    std::ifstream in(file, std::ios::binary | std::ios::ate);
    auto bytes = static_cast<std::streamoff>(in.tellg());
    if (bytes <= 0 || bytes % row ||
        (image ? bytes != 64 * row : bytes > 100 * row))
      std::exit(13);
    std::vector<float> data(bytes / sizeof(float));
    llama_batch batch{};
    batch.n_tokens = bytes / row;
    batch.embd = data.data();
    if (!in.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes) ||
        llama_decode(ctx, batch))
      std::exit(14);
  };
  bool reference = argc >= 5 && std::string(argv[4]) != "-";
  std::string system = "<|im_start|>system\nStreaming Omni Conversation.";
  system += reference ? "\n<|audio_start|>" : "<|im_end|>";
  std::vector<int> ids(64);
  int count = llama_tokenize(vocab, system.data(), system.size(), ids.data(),
                             ids.size(), false, true);
  if (count <= 0 || llama_decode(ctx, llama_batch_get_one(ids.data(), count)))
    return 5;
  if (reference) {
    attach(argv[4], false);
    push(151699);
    push(151645);
  }

  constexpr int listen = 151705, chunk_eos = 151718, end_turn = 151717;
  std::vector<int> forbidden{151722};
  std::ifstream mask(argv[3]);
  for (int token; mask >> token;) {
    if (token < 0 || token >= n)
      return 6;
    forbidden.push_back(token);
  }
  if (forbidden.size() != 6966)
    return 7;
  std::deque<int> history;
  std::ifstream input(argv[2], std::ios::binary);
  std::ofstream trace;
  if (auto path = std::getenv("MINICPMO_DUPLEX_LOGITS")) {
    trace.open(path, std::ios::binary);
    if (!trace)
      return 14;
  }
  std::vector<float> voice(10 * 4096);
  bool speaking = false;
  int frames = 0;
  while (input.read(reinterpret_cast<char *>(voice.data()),
                    voice.size() * sizeof(float))) {
    ++frames;
    push(151683);
    if (frames == 1 && argc == 6) {
      push(151669);
      attach(argv[5], true);
      push(151670);
    }
    llama_batch b{};
    b.n_tokens = 10;
    b.embd = voice.data();
    if (llama_decode(ctx, b))
      return 8;
    std::cout << '[';
    for (int j = 0; j < 20; ++j) {
      float *scores = llama_get_logits_ith(ctx, -1);
      if (!scores || (trace.is_open() &&
                      !trace.write(reinterpret_cast<const char *>(scores),
                                   n * sizeof(float))))
        return 15;
      int next = chunk_eos;
      if (j < 19 &&
          std::max_element(scores, scores + n) - scores != chunk_eos) {
        scores[chunk_eos] = -INFINITY;
        for (int token : forbidden)
          scores[token] = -INFINITY;
        for (int token : std::set<int>(history.begin(), history.end()))
          scores[token] /= 1.05f;
        next = std::max_element(scores, scores + n) - scores;
        history.push_back(next);
        if (history.size() > 512)
          history.pop_front();
        if (next == listen && speaking)
          next = 151703;
      }
      std::cout << (j ? "," : "") << next;
      push(next);
      if (next == listen || next == chunk_eos || next == 151721)
        break;
      speaking = next != end_turn;
    }
    std::cout << "]" << std::endl;
    push(151684);
  }
  llama_free(ctx);
  llama_model_free(model);
  llama_backend_free();
  return frames > 0 && input.eof() && !input.gcount() ? 0 : 9;
}
