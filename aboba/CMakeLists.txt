cmake_minimum_required(VERSION 3.20)

project(aboba)

set(CMAKE_CUDA_ARCHITECTURES 75-virtual)
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_executable(x main.cpp kernels.cu)
target_link_libraries(x PRIVATE CUDA::cudart)
