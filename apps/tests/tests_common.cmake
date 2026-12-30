
include_guard(GLOBAL)

option(USE_VULKAN "Enable Vulkan implementation" OFF)
option(USE_ISPC "Enable ISPC implementation" OFF)
option(USE_CUDA "Enable CUDA implementation" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

include(../../LiteMath.cmake)

if(USE_CUDA)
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
endif()

add_compile_definitions(
    _CRT_SECURE_NO_WARNINGS
    USE_STB_IMAGE
    USE_VOLK
)

add_subdirectory(../../volk volk)

include_directories(
    .
    ../..
    ../../utils
    ../../vkutils
    ../../RayTracing
)

link_libraries(volk::volk)

function(add_kslicer_test exe_name)
    add_executable(${exe_name} ${ARGN})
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
        )
    elseif(USE_VULKAN)
        target_compile_definitions(${exe_name} PRIVATE USE_VULKAN=1)
        target_sources(${exe_name} PRIVATE
            ${class}_generated.cpp
            ${class}_generated_init.cpp
            ${class}_generated_ds.cpp
        )
    elseif(USE_CUDA)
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

    if(USE_CUDA)
        target_link_libraries(${exe_name} PRIVATE tests_common_cuda)
    else()
        target_link_libraries(${exe_name} PRIVATE tests_common)
    endif()

    target_link_directories(${exe_name} PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/$<CONFIG>
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/RayTracing/$<CONFIG>
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests_common/build/RayTracing
        ${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/lib_win64
        ${CMAKE_CURRENT_SOURCE_DIR}/../../RayTracing/lib
    )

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

    set_target_properties(${exe_name} PROPERTIES VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()
