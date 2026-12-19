cmake_minimum_required(VERSION 3.20)

project(testapp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CUDA_ARCHITECTURES all)

enable_language(CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(testapp_cuda
    main.cpp
    kernel.cu
)

target_link_libraries(testapp_cuda PRIVATE CUDA::cudart)
