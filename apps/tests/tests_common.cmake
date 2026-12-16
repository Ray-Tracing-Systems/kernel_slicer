
include_guard(GLOBAL)

option(USE_VULKAN "Enable Vulkan implementation" ON)
option(USE_ISPC "Enable ISPC implementation" OFF)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenMP REQUIRED)

add_compile_definitions(
    _CRT_SECURE_NO_WARNINGS
    USE_STB_IMAGE
    USE_VULKAN
    USE_VOLK
)
add_compile_options(-Wno-attributes)

add_subdirectory(../../volk volk)

include_directories(
    .
    ../..
    ../../utils
    ../../LiteMath
    ../../LiteMath/external
    ../../vkutils
)

link_libraries(volk::volk)

add_subdirectory(../../RayTracing RayTracing)

link_libraries(CrossRT OpenMP::OpenMP_CXX)

# file(GLOB sources CONFIGURE_DEPENDS LIST_DIRECTORIES OFF *.cpp)
# list(FILTER sources EXCLUDE REGEX "_ispc\\.cpp$")

# if(USE_ISPC)
# add_compile_definitions(USE_ISPC)
# include_directories(../../LiteMathAux)
# file(GLOB ispc_sources CONFIGURE_DEPENDS LIST_DIRECTORIES OFF *_ispc.cpp *_kernels.o)
# list(APPEND sources ${ispc_sources} ../../LiteMathAux/ispc_tasksys.cpp)
# endif()

# add_executable(testapp
# ${sources}

# ../../vkutils/geom/cmesh.cpp
# ../../vkutils/vk_utils.cpp
# ../../vkutils/vk_copy.cpp
# ../../vkutils/vk_images.cpp
# ../../vkutils/vk_buffers.cpp
# ../../vkutils/vk_images.cpp
# ../../vkutils/vk_context.cpp
# ../../vkutils/vk_alloc_simple.cpp
# ../../vkutils/vk_pipeline.cpp
# ../../vkutils/vk_descriptor_sets.cpp
# ../../vkutils/ray_tracing/vk_rt_utils.cpp
# ../../vkutils/geom/vk_mesh.cpp
# ../../vkutils/external/samplers_vk.cpp

# ../../LiteScene/hydraxml.cpp
# ../../LiteScene/scene_mgr.cpp
# ../../LiteScene/cmesh4.cpp
# ../../LiteScene/3rd_party/pugixml.cpp
# ../../LiteScene/3rd_party/tinyexr/miniz.c

# ../../LiteMath/Image2d.cpp
# )
# set_target_properties(testapp PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
function(add_kslicer_test exe_name)
    if(USE_VULKAN)
        file(GLOB device_sources CONFIGURE_DEPENDS *_generated*.cpp)
    endif()

    if(USE_ISPC)
        add_compile_definitions(USE_ISPC)
        include_directories(../../LiteMathAux)
        file(GLOB device_sources CONFIGURE_DEPENDS *_ispc*.cpp *.o *_generated*.cpp)
        list(APPEND device_sources ../../LiteMathAux/ispc_tasksys.cpp)
    endif()

    message(STATUS "device_sources = ${device_sources}")

    add_executable(${exe_name}
        ${ARGN}
        ${device_sources}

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

    file(COPY ../../RayTracing/bin_win64/embree3.dll DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
    file(COPY ../../RayTracing/bin_win64/tbb12.dll DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

    set_target_properties(testapp PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()
