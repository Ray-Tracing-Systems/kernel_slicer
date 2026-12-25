cmake_minimum_required (VERSION 3.8)
project (test)

# get rid of annoying MSVC warnings.
add_definitions(-D_CRT_SECURE_NO_WARNINGS)

set (CMAKE_CXX_STANDARD 17)
option(USE_VULKAN "Enable Vulkan implementation" ON)
option(USE_CUDA   "Enable CUDA implementation (instead of Vulkan), software ray tracing only" OFF)

include_directories(".")
if(WIN32)
  link_directories(${ADDITIONAL_LIBRARY_DIRS})
endif()

find_package(OpenMP)
find_package(Vulkan)
include_directories(${Vulkan_INCLUDE_DIR})
include_directories("../../vkutils"
                    "../../volk"
                    "../../LiteMath"
                    "../../LiteScene"
                    "../../utils"
                    "../../RayTracing"
                    "../..")
                    

add_compile_definitions(USE_VOLK)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp -Wno-attributes")
if (CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_definitions(-D_DEBUG)
  #uncomment this to detect broken memory problems via gcc sanitizers
  #set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address -fsanitize-address-use-after-scope -fno-omit-frame-pointer -fsanitize=leak -fsanitize=undefined -fsanitize=bounds-strict")
else()
endif()

if(USE_CUDA) # before CrossRT: CUDA_MATH for its files too, the host class shares BVH data with it
  include(${CMAKE_CURRENT_SOURCE_DIR}/../../kslicer_cuda.cmake)
endif()
add_subdirectory(../../RayTracing ${CMAKE_CURRENT_BINARY_DIR}/RayTracing)

set(MAIN_SOURCE main.cpp
                test_class.cpp
                ../../LiteMath/Image2d.cpp
                ../../LiteScene/3rd_party/pugixml.cpp
                ../../LiteScene/hydraxml.cpp
                ../../LiteScene/cmesh4.cpp)

set(VK_SOURCE TestClass_generated.cpp
              TestClass_generated_ds.cpp
              TestClass_generated_init.cpp
              ../../vkutils/vk_utils.cpp
              ../../vkutils/vk_copy.cpp
              ../../vkutils/vk_context.cpp
              ../../vkutils/vk_alloc_simple.cpp
              ../../vkutils/vk_buffers.cpp
              ../../vkutils/vk_images.cpp
              ../../vkutils/vk_pipeline.cpp
              ../../vkutils/vk_descriptor_sets.cpp
              ../../vkutils/geom/cmesh.cpp
              ../../vkutils/ray_tracing/vk_rt_utils.cpp
              ../../vkutils/geom/vk_mesh.cpp
              ../../LiteScene/scene_mgr.cpp)

set(SOURCE ${MAIN_SOURCE})
if(USE_VULKAN)
  add_compile_definitions(USE_VULKAN)
  list(APPEND SOURCE ${VK_SOURCE})
endif()
add_executable(testapp ${SOURCE})
if(USE_CUDA)
  kslicer_add_cuda(testapp TestClass_generated_cuda)
endif()

set_target_properties(testapp PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
target_link_libraries(testapp LINK_PUBLIC CrossRT)
if(USE_VULKAN)
  add_subdirectory(../../volk ${CMAKE_CURRENT_BINARY_DIR}/volk) # built here: a clean checkout has no prebuilt libvolk
  target_link_libraries(testapp LINK_PUBLIC ${Vulkan_LIBRARY} volk::volk dl)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(testapp PUBLIC OpenMP::OpenMP_CXX)
endif()
