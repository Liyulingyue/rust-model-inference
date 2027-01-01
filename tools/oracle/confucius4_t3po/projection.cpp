// GGML CPU reference for decode and prefill with the checkpoint's first K matrix.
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
    std::ifstream input(dir + "x.f32", std::ios::binary | std::ios::ate);
    const auto bytes = input.tellg();
    if (bytes != width * 4 && bytes != 128 * width * 4) return 2;
    const int batch = bytes / (width * 4);
    std::vector<float> x(width * batch), weights(width * rows), y(rows * batch), importance(width, 1.0f);
    if (!input.seekg(0).read((char *)x.data(), bytes) ||
        !std::ifstream(dir + "k.f32", std::ios::binary).read((char *)weights.data(), width * rows * 4)) return 2;

    ggml_cpu_init();
    auto cpu = ggml_get_type_traits_cpu(type);
    if (!cpu->vec_dot) return 2;
    const auto stride = ggml_row_size(type, width);
    std::vector<char> packed(stride * rows), activation(ggml_row_size(cpu->vec_dot_type, width));
    const size_t size = ggml_quantize_chunk(type, weights.data(), packed.data(), 0, rows, width,
        ggml_quantize_requires_imatrix(type) ? importance.data() : nullptr);
    if (size != packed.size()) return 1;
    for (int i = 0; i < batch; ++i) {
        const auto * row = x.data() + i * width;
        if (cpu->vec_dot_type == GGML_TYPE_F32) {
            std::memcpy(activation.data(), row, activation.size());
        } else {
            ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(row, activation.data(), width);
        }
        for (int j = 0; j < rows; ++j) {
            cpu->vec_dot(width, &y[i * rows + j], 0, packed.data() + j * stride, 0, activation.data(), 0, 1);
        }
    }
    const auto prefix = dir + std::to_string(id);
    if (!std::ofstream(prefix + ".bin", std::ios::binary).write(packed.data(), size) ||
        !std::ofstream(prefix + ".f32", std::ios::binary).write((char *)y.data(), y.size() * sizeof(float))) return 1;
    std::cout << id << " " << ggml_type_name(type) << " " << size << "\n";
}
