cmake_minimum_required(VERSION 3.20)
project(test_057)
include(../tests_common.cmake)

add_kslicer_test(testapp test_class.cpp main.cpp)
