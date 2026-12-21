cmake_minimum_required(VERSION 3.16)
project(raymarch_sample)
option(USE_VULKAN "Enable Vulkan implementation" ON)
option(USE_CUDA   "Enable CUDA implementation (instead of Vulkan)" OFF)

set(CMAKE_CXX_STANDARD 17)

#set(CMAKE_ISPC_COMPILER ispc)
#include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/AddISPCExample.cmake)

if(WIN32)
    add_compile_definitions(WIN32)
    if(MSVC)
        add_compile_options(/EHsc)
    endif()
endif()

set (EXAMPLES_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

set (ISPC_SRC_NAME "raymarch") # => raymarch.ispc
set (TARGET_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/raymarch.cpp
                    ${CMAKE_CURRENT_SOURCE_DIR}/../LiteMath/Image2d.cpp
                    ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)
set (ISPC_IA_TARGETS "sse2-i32x4,sse4-i32x8,avx1-i32x8,avx2-i32x8,avx512knl-i32x16,avx512skx-i32x16" CACHE STRING "ISPC IA targets")
set (ISPC_ARM_TARGETS "neon" CACHE STRING "ISPC ARM targets")
set (DATA_FILES )
#${CMAKE_CURRENT_SOURCE_DIR}/camera.dat
#${CMAKE_CURRENT_SOURCE_DIR}/density_highres.vol
#${CMAKE_CURRENT_SOURCE_DIR}/density_lowres.vol
link_directories("../volk")
include_directories("../vkutils"
                    "../volk" 
                    "../LiteMath" 
                    "../loader_utils"
                    "../geo_utils"
                    "../utils")
add_compile_definitions(USE_VOLK)
set(UTILS_SRC   ../vkutils/geom/cmesh.cpp
                ../vkutils/vk_utils.cpp
                ../vkutils/vk_copy.cpp
                ../vkutils/vk_images.cpp
                ../vkutils/vk_buffers.cpp
                ../vkutils/vk_images.cpp
                ../vkutils/vk_context.cpp
                ../vkutils/vk_alloc_simple.cpp
                ../vkutils/vk_pipeline.cpp
                ../vkutils/vk_descriptor_sets.cpp)

#add_ispc_example(NAME "raymarch"
#        ISPC_IA_TARGETS ${ISPC_IA_TARGETS}
#        ISPC_ARM_TARGETS ${ISPC_ARM_TARGETS}
#        ISPC_SRC_NAME ${ISPC_SRC_NAME}
#        TARGET_SOURCES ${TARGET_SOURCES}
#        USE_COMMON_SETTINGS
#        DATA_FILES ${DATA_FILES}
#        )

set(SOURCE main.cpp
           raymarch.cpp
           ../LiteMath/Image2d.cpp)
if(USE_VULKAN)
  add_compile_definitions(USE_VULKAN)
  list(APPEND SOURCE ${UTILS_SRC}
                     raymarch_generated.cpp
                     raymarch_generated_ds.cpp
                     raymarch_generated_init.cpp)
endif()
add_executable(testapp ${SOURCE})
if(USE_CUDA)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../kslicer_cuda.cmake)
  kslicer_add_cuda(testapp raymarch_generated_cuda)
endif()

target_link_libraries(testapp LINK_PUBLIC ${Vulkan_LIBRARY} volk dl)