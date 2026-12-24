# Writes a binary file as a C++ array (OptiX IR of kernels which trace rays, see kslicer_add_cuda in kslicer_cuda.cmake):
#   cmake -DINPUT=<file> -DOUTPUT=<file.cpp> -DNAME=<symbol> -P kslicer_embed.cmake
# gives 'extern const unsigned char NAME[]' and 'extern const size_t NAME_size'.
file(READ ${INPUT} hex HEX)
string(LENGTH "${hex}" len)
math(EXPR size "${len} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "((0x..,){16})" "\\1\n" bytes "${bytes}")
file(WRITE ${OUTPUT} "// generated from ${INPUT} by kslicer_embed.cmake\n#include <cstddef>\nextern const unsigned char ${NAME}[] = {\n${bytes}\n};\nextern const size_t ${NAME}_size = ${size};\n")
