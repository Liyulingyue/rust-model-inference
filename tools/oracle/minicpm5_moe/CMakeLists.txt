cmake_minimum_required(VERSION 3.14)
project(minicpm5_moe_oracle LANGUAGES C CXX)

add_subdirectory("${LLAMA_SOURCE}" llama.cpp EXCLUDE_FROM_ALL)
add_executable(minicpm5-llama-oracle oracle.cpp)
target_compile_features(minicpm5-llama-oracle PRIVATE cxx_std_17)
target_link_libraries(minicpm5-llama-oracle PRIVATE llama-common)
set_target_properties(minicpm5-llama-oracle PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
