cmake_minimum_required(VERSION 3.20)
project(test_100)
include(../tests_common.cmake)

add_kslicer_test(testapp test_class.cpp main.cpp)
