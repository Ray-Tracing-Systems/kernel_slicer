
find_package(OpenMP REQUIRED)

set(LITEMATH_DIR ${CMAKE_CURRENT_LIST_DIR}/LiteMath)
add_library(LiteMath INTERFACE)

set(LITEMATH_INCLUDE_DIRS
    ${LITEMATH_DIR}
    ${LITEMATH_DIR}/external
    ${LITEMATH_DIR}/../LiteMathAux
)

target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
target_compile_definitions(LiteMath INTERFACE HALFFLOAT CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
target_link_libraries(LiteMath INTERFACE ${OpenMP_CXX_LIBRARIES})

if(MSVC)
    target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/external:W0>)
    target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/openmp:llvm>)
    target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
    target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/openmp:llvm>)
else()
    target_compile_options(LiteMath INTERFACE ${OpenMP_CXX_FLAGS})
endif()

foreach(i IN LISTS LITEMATH_INCLUDE_DIRS)
    if(MSVC)
        target_include_directories(LiteMath SYSTEM INTERFACE $<$<COMPILE_LANGUAGE:CXX>:${i}>)
        target_compile_options(LiteMath INTERFACE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/external:I"${i}">)
    else()
        target_include_directories(LiteMath SYSTEM INTERFACE ${i})
    endif()
endforeach()
