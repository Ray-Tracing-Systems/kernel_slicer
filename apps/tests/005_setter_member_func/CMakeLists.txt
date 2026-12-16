cmake_minimum_required(VERSION 3.20)
project(test_005)
include(../tests_common.cmake)

add_kslicer_test(testapp test_class.cpp test_class_gpu.cpp main.cpp)
