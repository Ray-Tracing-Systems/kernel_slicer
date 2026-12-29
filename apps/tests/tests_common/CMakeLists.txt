cmake_minimum_required(VERSION 3.20)

project(tests_common)

set(CMAKE_CXX_STANDARD 17)
set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../..)

add_subdirectory(${ROOT_DIR}/volk volk)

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
    ${CrossRT_sources}
    ${vkutils_SOURCES}
    ${LiteScene_SOURCES}
    ${LiteImage_SOURCES}
)
target_compile_definitions(tests_common PUBLIC _CRT_SECURE_NO_WARNINGS USE_STB_IMAGE USE_VULKAN USE_VOLK)
target_include_directories(tests_common PUBLIC ../.. ../../utils ../../vkutils ../../RayTracing)
target_link_libraries(tests_common PUBLIC LiteMath volk::volk)
