cmake_minimum_required(VERSION 3.20)
project(test_114)
include(../tests_common.cmake)

option(USE_CUDA_MATH "Vulkan or ISPC with LiteMath types of CUDA layout (kslicer must be run with kmake_cuda_math.json)" OFF)
if(USE_CUDA_MATH)
  add_compile_definitions(CUDA_MATH) # must be the same as 'defines' of the kslicer config: the generated code checks the layout of structs
endif()

add_kslicer_test(testapp test_class.cpp main.cpp)
