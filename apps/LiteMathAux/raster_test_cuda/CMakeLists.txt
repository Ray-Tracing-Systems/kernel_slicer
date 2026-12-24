cmake_minimum_required(VERSION 3.18)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(raster_test_cuda LANGUAGES CXX CUDA)

# the GPU rasterizer of the CUDA back end (../../../templates_cuda/kslicer_cuda_raster.h) against the C++ reference
# LiteRS (../raster.h): bit exact comparison on random scenes
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_definitions(CUDA_MATH) # all files of a CUDA project: the same layout of LiteMath types
include_directories(".." "../../LiteMath" "../../../templates_cuda")
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math> $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wno-attributes>)

add_executable(raster_test_cuda main.cpp gpu.cu ../../LiteMath/Image2d.cpp)
