// Component probe for the pinned GGML CPU backend. Input is one actual
// normalized hidden row and the BF16 checkpoint's first K matrix widened to F32.
#include "ggml-cpu.h"
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: projection directory ggml-type-id\n";
        return 2;
    }
    const std::string dir = std::string(argv[1]) + "/";
    const int id = std::stoi(argv[2]);
    if (id < 0 || id >= GGML_TYPE_COUNT) return 2;
    const auto type = static_cast<ggml_type>(id);
    constexpr int width = 5120, rows = 1024;
    std::vector<float> x(width), weights(width * rows), y(rows), importance(width, 1.0f);
    if (!std::ifstream(dir + "x.f32", std::ios::binary).read((char *)x.data(), width * 4) ||
        !std::ifstream(dir + "k.f32", std::ios::binary).read((char *)weights.data(), width * rows * 4)) return 2;

    ggml_cpu_init();
    auto cpu = ggml_get_type_traits_cpu(type);
    if (!cpu->vec_dot) return 2;
    const auto stride = ggml_row_size(type, width);
    std::vector<char> packed(stride * rows), activation(ggml_row_size(cpu->vec_dot_type, width));
    const size_t size = ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, width,
        ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr);
    if (size != packed.size()) return 1;
    if (cpu->vec_dot_type == GGML_TYPE_F32) {
        std::memcpy(activation.data(), x.data(), activation.size());
    } else {
        ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(x.data(), activation.data(), width);
    }
    for (int j = 0; j < rows; ++j) {
        cpu->vec_dot(width, &y[j], 0, packed.data() + j * stride, 0, activation.data(), 0, 1);
    }
    const auto prefix = dir + std::to_string(id);
    if (!std::ofstream(prefix + ".bin", std::ios::binary).write(packed.data(), size) ||
        !std::ofstream(prefix + ".f32", std::ios::binary).write((char *)y.data(), rows * 4)) return 1;
    std::cout << id << " " << ggml_type_name(type) << " " << size << "\n";
}
