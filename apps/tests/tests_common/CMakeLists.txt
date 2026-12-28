cmake_minimum_required(VERSION 3.20)

project(tests_common)

set(CMAKE_CXX_STANDARD 17)

include(../../LiteMath.cmake)

add_compile_definitions(
    _CRT_SECURE_NO_WARNINGS
    USE_STB_IMAGE
    USE_VULKAN
    USE_VOLK
)
# add_compile_options(-Wno-attributes)
# add_compile_options(${OpenMP_CXX_FLAGS})
add_subdirectory(../../volk volk)

include_directories(
    .
    ../..
    ../../utils
    # ../../LiteMath
    # ../../LiteMath/external
    ../../vkutils
)

link_libraries(volk::volk)

add_subdirectory(../../RayTracing RayTracing)

# target_include_directories(CrossRT SYSTEM PUBLIC ../../LiteMath ../../LiteMath/external)
    
# link_libraries(CrossRT)

target_link_libraries(CrossRT PUBLIC LiteMath)

add_library(tests_common STATIC
    ../../vkutils/geom/cmesh.cpp
    ../../vkutils/vk_utils.cpp
    ../../vkutils/vk_copy.cpp
    ../../vkutils/vk_images.cpp
    ../../vkutils/vk_buffers.cpp
    ../../vkutils/vk_images.cpp
    ../../vkutils/vk_context.cpp
    ../../vkutils/vk_alloc_simple.cpp
    ../../vkutils/vk_pipeline.cpp
    ../../vkutils/vk_descriptor_sets.cpp
    ../../vkutils/ray_tracing/vk_rt_utils.cpp
    ../../vkutils/geom/vk_mesh.cpp
    ../../vkutils/external/samplers_vk.cpp

    ../../LiteScene/hydraxml.cpp
    ../../LiteScene/scene_mgr.cpp
    ../../LiteScene/cmesh4.cpp
    ../../LiteScene/3rd_party/pugixml.cpp
    ../../LiteScene/3rd_party/tinyexr/miniz.c

    ../../LiteMath/Image2d.cpp
)
target_link_libraries(tests_common PUBLIC CrossRT)
