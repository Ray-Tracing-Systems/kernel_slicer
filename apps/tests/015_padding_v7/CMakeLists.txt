cmake_minimum_required(VERSION 3.20)
project(test_015)
include(../tests_common.cmake)

add_kslicer_test(testapp test_class.cpp main.cpp)
