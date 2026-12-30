cmake_minimum_required(VERSION 3.20)

project(OptiX)

if(POLICY CMP0135)
	cmake_policy(SET CMP0135 NEW)
	set(CMAKE_POLICY_DEFAULT_CMP0135 NEW)
endif()

include(FetchContent)
FetchContent_Declare(
    OptiX
    URL https://github.com/NVIDIA/optix-dev/archive/refs/tags/v9.1.0.zip
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external/OptiX-9.1.0
)
FetchContent_MakeAvailable(OptiX)

set(OptiX_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/external/OptiX-9.1.0/include)

add_library(OptiX INTERFACE)
target_include_directories(OptiX SYSTEM INTERFACE ${OptiX_INCLUDE_DIR})

add_library(OptiX::OptiX ALIAS OptiX)
