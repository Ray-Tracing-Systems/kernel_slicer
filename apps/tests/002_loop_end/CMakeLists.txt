cmake_minimum_required(VERSION 3.20)
project(test_002)
include(../tests_common.cmake)

if(USE_CUDA)
  add_kslicer_test(testapp test_class.cpp test_class_gpu_for_cuda.cpp main.cpp) # hand-written host code for CUDA
else()
  add_kslicer_test(testapp test_class.cpp test_class_gpu.cpp main.cpp)
endif()
