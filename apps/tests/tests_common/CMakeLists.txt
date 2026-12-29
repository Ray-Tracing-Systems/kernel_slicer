cmake_minimum_required(VERSION 3.20)

project(tests_common)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        RESULT_VARIABLE NVIDIA_SMI_RESULT
        OUTPUT_VARIABLE NVIDIA_SMI_OUTPUT
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    if(NVIDIA_SMI_RESULT EQUAL 0 AND NOT NVIDIA_SMI_OUTPUT STREQUAL "")
        # Convert compute capabilities (e.g. 8.6) to CMake architectures (86).
        string(REGEX REPLACE "[ \t\r\n]" "" NVIDIA_SMI_OUTPUT "${NVIDIA_SMI_OUTPUT}")
        string(REGEX REPLACE "\\." "" NVIDIA_SMI_OUTPUT "${NVIDIA_SMI_OUTPUT}")
        string(REPLACE "\n" ";" NVIDIA_SMI_OUTPUT "${NVIDIA_SMI_OUTPUT}")

        # Remove duplicate architectures (multiple GPUs).
        list(REMOVE_DUPLICATES NVIDIA_SMI_OUTPUT)

        set(CMAKE_CUDA_ARCHITECTURES "${NVIDIA_SMI_OUTPUT}")

        message(STATUS "Detected CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

    else()
        # Fallback when NVIDIA GPU or nvidia-smi is unavailable.
        set(CMAKE_CUDA_ARCHITECTURES 75-virtual)

        message(STATUS "No NVIDIA GPU detected. Using CUDA architecture 75-virtual")
    endif()
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

find_path(OptiX_INCLUDE_DIR optix.h HINTS ${OptiX_INSTALL_DIR}/include $ENV{OptiX_INSTALL_DIR}/include /opt/optix/include)

if(OptiX_INCLUDE_DIR AND NOT DEFINED USE_OPTIX)
    set(USE_OPTIX ON)
endif()

add_subdirectory(${ROOT_DIR}/volk volk EXCLUDE_FROM_ALL)

include(${ROOT_DIR}/LiteMath.cmake)
set(LiteImage_SOURCES ${LiteMath_DIR}/Image2d.cpp)

set(vkutils_DIR ${ROOT_DIR}/vkutils)
set(vkutils_SOURCES
    geom/cmesh.cpp
    vk_utils.cpp
    vk_copy.cpp
    vk_images.cpp
    vk_buffers.cpp
    vk_images.cpp
    vk_context.cpp
    vk_alloc_simple.cpp
    vk_pipeline.cpp
    vk_descriptor_sets.cpp
    ray_tracing/vk_rt_utils.cpp
    geom/vk_mesh.cpp
    external/samplers_vk.cpp
)
list(TRANSFORM vkutils_SOURCES PREPEND ${vkutils_DIR}/)

set(LiteScene_DIR ${ROOT_DIR}/LiteScene)
set(LiteScene_SOURCES
    hydraxml.cpp
    scene_mgr.cpp
    cmesh4.cpp
    3rd_party/pugixml.cpp
    3rd_party/tinyexr/miniz.c
)
list(TRANSFORM LiteScene_SOURCES PREPEND ${LiteScene_DIR}/)

set(CrossRT_DIR ${ROOT_DIR}/RayTracing)
add_subdirectory(${CrossRT_DIR} RayTracing EXCLUDE_FROM_ALL)
get_target_property(CrossRT_SOURCES CrossRT SOURCES)
list(TRANSFORM CrossRT_SOURCES PREPEND ${CrossRT_DIR}/)

add_library(tests_common STATIC
    ${CrossRT_SOURCES}
    ${vkutils_SOURCES}
    ${LiteScene_SOURCES}
    ${LiteImage_SOURCES}
)
target_compile_definitions(tests_common PUBLIC _CRT_SECURE_NO_WARNINGS USE_STB_IMAGE USE_VULKAN USE_VOLK)
target_include_directories(tests_common PUBLIC ../.. ../../utils ../../vkutils ../../RayTracing)
target_link_libraries(tests_common PUBLIC LiteMath volk::volk)

add_library(tests_common_cuda STATIC
    ${CrossRT_SOURCES}
    ${CrossRT_DIR}/OptixRT.cpp
    ${vkutils_SOURCES}
    ${LiteScene_SOURCES}
    ${LiteImage_SOURCES}
)
target_compile_definitions(tests_common_cuda PUBLIC _CRT_SECURE_NO_WARNINGS USE_STB_IMAGE USE_VULKAN USE_VOLK CUDA_MATH)
target_include_directories(tests_common_cuda PUBLIC ../.. ../../utils ../../vkutils ../../RayTracing ${OptiX_INCLUDE_DIR})
target_link_libraries(tests_common_cuda PUBLIC LiteMath volk::volk CUDA::cudart CUDA::cuda_driver)
