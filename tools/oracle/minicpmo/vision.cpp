#include "mtmd.h"
#include <cstdio>
#include <cstring>
#include <vector>
int main(int argc, char **argv) {
  if (argc != 4) {
    fprintf(stderr, "usage: %s language.gguf vision.gguf red.f32\n", argv[0]);
    return 7;
  }
  llama_backend_init();
  auto p = llama_model_default_params();
  p.n_gpu_layers = 0;
  auto m = llama_model_load_from_file(argv[1], p);
  if (!m)
    return 1;
  auto opts = mtmd_context_params_default();
  opts.use_gpu = false;
  opts.n_threads = 8;
  opts.warmup = false;
  auto v = mtmd_init_from_file(argv[2], m, opts);
  if (!v)
    return 2;
  std::vector<unsigned char> pixels(448 * 448 * 3);
  for (int i = 0; i < 448 * 448; ++i) {
    pixels[i * 3] = 255;
  }
  const auto bitmap = mtmd_bitmap_init(448, 448, pixels.data());
  auto parts = mtmd_input_chunks_init();
  mtmd_input_text input{};
  input.text = mtmd_default_marker();
  input.text_len = strlen(input.text);
  input.parse_special = true;
  if (mtmd_tokenize(v, parts, &input, &bitmap, 1))
    return 3;
  for (size_t i = 0; i < mtmd_input_chunks_size(parts); i++) {
    auto chunk = mtmd_input_chunks_get(parts, i);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
      if (mtmd_encode_chunk(v, chunk))
        return 4;
      auto n = mtmd_input_chunk_get_n_tokens(chunk);
      FILE *file = fopen(argv[3], "wb");
      if (!file)
        return 8;
      if (fwrite(mtmd_get_output_embd(v), sizeof(float), 4096 * n, file) !=
          4096 * n)
        return 9;
      if (fclose(file))
        return 10;
      if (n != 64)
        return 5;
      mtmd_input_chunks_free(parts);
      mtmd_bitmap_free(bitmap);
      mtmd_free(v);
      llama_model_free(m);
      llama_backend_free();
      return 0;
    }
  }
  return 6;
}
