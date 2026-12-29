
include_guard(GLOBAL)

option(USE_VULKAN "Enable Vulkan implementation" OFF)
option(USE_ISPC "Enable ISPC implementation" OFF)
option(USE_CUDA   "Enable CUDA implementation" OFF)

# add_subdirectory(../tests_common tests_common EXCLUDE_FROM_ALL)
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CUDA_STANDARD 17)

include(../../LiteMath.cmake)

# set(CMAKE_CUDA_FLAGS "-O")
# if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
# set(CMAKE_CUDA_ARCHITECTURES 86)
# endif()
# if(USE_CUDA)
    # include(${CMAKE_CURRENT_LIST_DIR}/../kslicer_cuda.cmake) # CUDA_MATH and USE_CUDA for all files, nvcc options
# endif()

# find_package(OpenMP REQUIRED)

if (USE_CUDA)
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

find_path(OptiX_INCLUDE_DIR optix.h HINTS ${OptiX_INSTALL_DIR}/include $ENV{OptiX_INSTALL_DIR}/include /opt/optix/include)

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)
set(CMAKE_CUDA_STANDARD 17)
endif()

add_compile_definitions(
    _CRT_SECURE_NO_WARNINGS
    USE_STB_IMAGE
    # USE_VULKAN
    USE_VOLK
)

# if(NOT MSVC)
#     add_compile_options(-Wno-attributes)
# endif()

# if (MSVC)
#     add_compile_options(-openmp:llvm)
# endif()

add_subdirectory(../../volk volk)

include_directories(
    .
    ../..
    ../../utils

    # ../../LiteMath
    # ../../LiteMath/external
    ../../vkutils
    ../../RayTracing
)

link_libraries(volk::volk)

# # add_subdirectory(../../RayTracing RayTracing)
# link_libraries(OpenMP::OpenMP_CXX)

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
# function(_kslicer_read_config config_path prefix)
# # ------------------------------- Reading config file ------------------------------- #
# file(READ ${config_path} config)

# # ------------------------------- Parsing config ------------------------------- #
# string(JSON class GET ${config} mainClass)
# string(JSON base_dir GET ${config} baseDirectory)
# string(JSON source0 GET ${config} source 0)
# string(JSON shader_compiler GET ${config} options -shaderCC)
# string(JSON suffix GET ${config} options -suffix)

# if(KSLICER_DEBUG)
# message(STATUS "config.mainClass == \"${class}\"")
# message(STATUS "config.baseDirectory == \"${base_dir}\"")
# message(STATUS "config.source[0] ==  \"${source0}\"")
# message(STATUS "config.options[\"-shaderCC\"] == \"${shader_compiler}\"")
# message(STATUS "config.options[\"-suffix\"] == \"${suffix}\"")
# endif()

# # ----------------------------- Validating suffix ---------------------------- #
# if(NOT(suffix MATCHES "^_.*$"))
# message(WARNING "Suffix does not start with `_` at ${config_path} (config.options[\"-suffix\"] == \"${suffix}\").")
# endif()

# # -------------------------- Calculating paths -------------------------- #
# get_filename_component(config_dir ${config_path} DIRECTORY)
# set(base_dir ${config_dir}/${base_dir})
# get_filename_component(class_dir ${base_dir}/${source0} DIRECTORY)
# set(rawname ${class_dir}/${class}${suffix})
# set(shaders_dir ${class_dir}/shaders${suffix})

# if(KSLICER_DEBUG)
# message(STATUS "Config directory: ${config_dir}")
# message(STATUS "Base directory: ${base_dir}")
# message(STATUS "Class directory: ${class_dir}")
# message(STATUS "Raw name: ${rawname}")
# message(STATUS "Shaders directory: ${shaders_dir}")
# endif()

# # ------------------------------- Host sources ------------------------------- #
# set(host_sources
# ${rawname}.h
# ${rawname}.cpp
# ${rawname}_ds.cpp
# ${rawname}_init.cpp
# )

# if(KSLICER_DEBUG)
# foreach(i IN LISTS host_sources)
# message(STATUS "Host sources: ${i}")
# endforeach()
# endif()

# # ------------------------------- Build script ------------------------------- #
# if(shader_compiler STREQUAL "glsl")
# set(script build)
# elseif(shader_compiler STREQUAL "slang")
# set(script build_slang)
# elseIf(shader_compiler STREQUAL "wgpu")
# set(script build_slang)
# else()
# message(FATAL_ERROR "Unexpected value `${shader_compiler}` for config.options[\"-shaderCC\"] at ${config_path}")
# endif()

# if(WIN32)
# string(APPEND script .bat)
# else()
# string(APPEND script ".sh")
# endif()

# if(KSLICER_DEBUG)
# message(STATUS "Build script: ${script}")
# endif()

# # ----------------------------- Returning values ----------------------------- #
# set(${prefix}class ${class} PARENT_SCOPE)
# set(${prefix}suffix ${suffix} PARENT_SCOPE)
# set(${prefix}host_sources ${host_sources} PARENT_SCOPE)
# set(${prefix}shaders_dir ${shaders_dir} PARENT_SCOPE)
# set(${prefix}script ${script} PARENT_SCOPE)
# endfunction()
function(add_kslicer_test exe_name)
    # string(JSON base_dir GET ${config} baseDirectory)
    # string(JSON source0 GET ${config} source 0)
    # string(JSON shader_compiler GET ${config} options -shaderCC)
    # string(JSON suffix GET ${config} options -suffix)
    # if(USE_VULKAN)
    # file(GLOB device_sources CONFIGURE_DEPENDS *_generated*.cpp)
    # endif()

    # if(USE_ISPC)
    # add_compile_definitions(USE_ISPC)
    # include_directories(../../LiteMathAux)
    # file(GLOB device_sources CONFIGURE_DEPENDS *_ispc*.cpp *.o *_generated*.cpp)
    # list(APPEND device_sources ../../LiteMathAux/ispc_tasksys.cpp)
    # endif()

    # message(STATUS "device_sources = ${device_sources}")
    add_executable(${exe_name}
        ${ARGN}

        # ${device_sources}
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
    )
    # target_compile_definitions(${exe_name} PRIVATE HALFFLOAT)
    target_link_libraries(${exe_name} PRIVATE LiteMath)

    file(GLOB config_files "kmake*.json")
    list(GET config_files 0 config_file)
    file(READ ${config_file} config)

    string(JSON class GET ${config} mainClass)

    if(USE_ISPC)
        target_compile_definitions(${exe_name} PRIVATE USE_ISPC=1)
        target_sources(${exe_name} PRIVATE
            ${class}_ispc.cpp
            ${class}_kernels.o
            ../../LiteMathAux/ispc_tasksys.cpp
            # ${class}_generated.cpp
            # ${class}_generated_init.cpp
            # ${class}_generated_ds.cpp
        )
    elseif(USE_VULKAN)
        target_compile_definitions(${exe_name} PRIVATE USE_VULKAN=1)
        target_sources(${exe_name} PRIVATE
            ${class}_generated.cpp
            ${class}_generated_init.cpp
            ${class}_generated_ds.cpp
        )
    elseif(USE_CUDA)
        # host class: compiled by the host compiler; kernels and the runtime: by nvcc (see apps/kslicer_cuda.cmake)
        # CrossRT is built with the test: the one of tests_common/build has no CUDA_MATH, and the host class shares BVH data with it
        # if(NOT TARGET CrossRT)
            # kernels which trace rays with OptiX: OptixRT (CrossRT_optix), CrossRT is compiled here with CUDA_MATH
            # include_directories(SYSTEM ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath/external ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteScene)
            # add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing ${CMAKE_BINARY_DIR}/RayTracing EXCLUDE_FROM_ALL)
    # target_compile_options()(CrossRT PRIVATE )
            # target_include_directories(CrossRT SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath/external ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteScene)
            # target_link_libraries(CrossRT PUBLIC LiteMath)
        # endif()
        # Image2d.cpp is compiled here with CUDA_MATH, not taken from tests_common: with CUDA_MATH float4 is aligned to 16
        # and the layout of structs like LiteImage::Sampler differs from the one in tests_common (built without CUDA_MATH)
        # target_sources(${exe_name} PRIVATE ../../LiteMath/Image2d.cpp)
        # kslicer_add_cuda(${exe_name} ${class}_generated_cuda)
        # if (TARGET ${exe_name}_optix)
            # target_sources(${exe_name} PRIVATE ../../RayTracing/OptixRT.cpp)
        # endif()
        # if (TARGET CrossRT_optix)
            # target_include_directories(CrossRT_optix SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteMath/external ${CMAKE_CURRENT_SOURCE_DIR}/../../LiteScene)
            # target_link_libraries(CrossRT_optix PUBLIC LiteMath)
        # endif()
        # target_include_directories(${exe_name}_cuda SYSTEM PUBLIC ../../LiteMath ../../LiteMath/external ../../LiteMathAux ../../LiteMath/extended) # LiteMathAux: neural.h of LiteNN

        # get_target_property(x CUDA::cudart MSVC_RUNTIME_LIBRARY)
        # message(STATUS "x = ${x}")
        target_sources(${exe_name} PRIVATE ${class}_generated_cuda.cpp)
        add_library(${exe_name}_cuda STATIC ${class}_generated_cuda.cu kslicer_cuda_rt.cu)
        target_compile_definitions(${exe_name}_cuda PUBLIC USE_CUDA CUDA_MATH)
        target_include_directories(${exe_name}_cuda PUBLIC ${OptiX_INCLUDE_DIR})
        target_link_libraries(${exe_name}_cuda PUBLIC CUDA::cudart CUDA::cuda_driver LiteMath)
        set_target_properties(${exe_name}_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        target_link_libraries(${exe_name} PRIVATE ${exe_name}_cuda)

        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${class}_generated_cuda_kernels.h)
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${class}_generated_cuda_optix.cu)
          add_library(${exe_name}_optix OBJECT ${class}_generated_cuda_optix.cu)
          set_target_properties(${exe_name}_optix PROPERTIES CUDA_OPTIX_COMPILATION ON)
          target_include_directories(${exe_name}_optix PRIVATE ${OptiX_INCLUDE_DIR})
          add_custom_command(TARGET ${exe_name}_cuda POST_BUILD COMMAND 
            ${CMAKE_COMMAND} -E copy "$<TARGET_OBJECTS:${exe_name}_optix>" "${CMAKE_CURRENT_SOURCE_DIR}/"
          )
          target_link_libraries(${exe_name}_optix PUBLIC LiteMath)
          target_compile_definitions(${exe_name}_optix PUBLIC USE_CUDA CUDA_MATH)
          target_compile_definitions(${exe_name}_cuda PUBLIC USE_OPTIX)
        endif()
    endif()

    if (USE_CUDA)
        target_link_libraries(${exe_name} PRIVATE tests_common_cuda)
    else()
        target_link_libraries(${exe_name} PRIVATE tests_common)
    endif()

    # target_include_directories(${exe_name} SYSTEM PRIVATE ../../LiteMath ../../LiteMath/external ../../LiteMathAux)

    # if(MSVC)
        # target_compile_options(${exe_name} PRIVATE -openmp:llvm)
    # endif()

    # target_include_directories(${exe_name} PRIVATE $<TARGET_PROPERTY:tests_common,INCLUDE_DIRECTORIES>)
    target_link_directories(${exe_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/$<CONFIG>
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/RayTracing/$<CONFIG>
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/RayTracing
        ${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/lib_win64
        ${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/lib
    )
    # tests_common and CrossRT are linked by name from tests_common/build. CMake adds dependencies of such a library from
    # the cache entry <name>_LIB_DEPENDS: a build folder configured earlier with add_subdirectory(RayTracing) keeps
    # CrossRT_LIB_DEPENDS=CrossRT_embree, then -lCrossRT_embree breaks linking. Real targets do not use these entries.
    # foreach(lib tests_common CrossRT)
        # if(NOT TARGET ${lib})
            # unset(${lib}_LIB_DEPENDS CACHE)
        # endif()
    # endforeach()
    target_link_libraries(${exe_name} PRIVATE tests_common embree3)

    add_custom_command(
        TARGET ${exe_name}
        POST_BUILD
        COMMAND cmake -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/bin_win64/embree3.dll"
        "$<TARGET_FILE_DIR:${exe_name}>"
    )
    add_custom_command(
        TARGET ${exe_name}
        POST_BUILD
        COMMAND cmake -E copy
        "${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/bin_win64/tbb12.dll"
        "$<TARGET_FILE_DIR:${exe_name}>"
    )

    # file(COPY ../../RayTracing/bin_win64/embree3.dll DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
    # file(COPY ../../RayTracing/bin_win64/tbb12.dll DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
    set_target_properties(${exe_name} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()
