cmake_minimum_required (VERSION 3.8)
project (test)

# get rid of annoying MSVC warnings.
add_definitions(-D_CRT_SECURE_NO_WARNINGS)
set (CMAKE_CXX_STANDARD 17)
option(USE_VULKAN "Enable Vulkan code" ON)
option(USE_ISPC "Enable ISPC code" OFF)
option(USE_CUDA "Enable CUDA code (instead of Vulkan)" OFF)

include_directories(".")
if(WIN32)
  link_directories(${ADDITIONAL_LIBRARY_DIRS})
endif()

if (CMAKE_SYSTEM_PROCESSOR MATCHES "arm" )
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mfpu=neon")
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}")
message(STATUS ${CMAKE_CURRENT_SOURCE_DIR})

find_package(OpenMP)
find_package(Vulkan)
find_package(FreeImage REQUIRED)
include_directories(${Vulkan_INCLUDE_DIR})
include_directories(${FREEIMAGE_INCLUDE_DIRS})
include_directories("../vkutils" "../volk" "../LiteMath" "../utils")
link_directories("../volk")

add_compile_definitions(USE_VOLK)
if(USE_ISPC)
  add_compile_definitions(USE_ISPC)
endif()

#uncomment this to detect broken memory problems via gcc sanitizers
#set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fsanitize-address-use-after-scope -fno-omit-frame-pointer -fsanitize=leak -fsanitize=undefined -fsanitize=bounds-strict")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -Wno-attributes")

set(MAIN_SOURCE main.cpp 
                test_class.cpp
                ../LiteMath/Image2d.cpp
                imageutils.cpp)

set(ISPC_SOURCE test_class_ispc.cpp
                test_class_kernels.o
                 ../LiteMathAux/ispc_tasksys.cpp)

set(VKGEN_SOURCE test_class_generated.cpp 
                 test_class_generated_ds.cpp
                 test_class_generated_init.cpp)

set(VKUTILS_SOURCE ../vkutils/vk_utils.cpp
                   ../vkutils/vk_copy.cpp
                   ../vkutils/vk_buffers.cpp
                   ../vkutils/vk_images.cpp
                   ../vkutils/vk_context.cpp
                   ../vkutils/vk_alloc_simple.cpp
                   ../vkutils/vk_pipeline.cpp
                   ../vkutils/vk_descriptor_sets.cpp)                

set(SOURCE ${MAIN_SOURCE})
if(USE_VULKAN)
  add_compile_definitions(USE_VULKAN)
  list(APPEND SOURCE ${VKGEN_SOURCE} ${VKUTILS_SOURCE})
endif()
if(USE_ISPC)
  list(APPEND SOURCE ${ISPC_SOURCE})
endif()
add_executable(testapp ${SOURCE})
if(USE_CUDA)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../kslicer_cuda.cmake)
  kslicer_add_cuda(testapp test_class_generated_cuda)
endif()

set_target_properties(testapp PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
target_link_libraries(testapp LINK_PUBLIC ${Vulkan_LIBRARY} ${FREEIMAGE_LIBRARIES} OpenMP::OpenMP_CXX volk dl)
