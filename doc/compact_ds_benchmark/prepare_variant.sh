#!/bin/bash
# Generates HydraCore3 GPU code with the given '-compact_ds' level, compiles shaders, builds 'bench_rt'
# and puts the binary with its shaders to <out_dir> (run benchmark from <out_dir>: shaders are loaded from './deffered/...').
#
# usage: prepare_variant.sh <kslicer_repo> <HydraCore3_dir> <hydra_build_dir> <kmake.json> <compact_level> <out_dir>
#   <hydra_build_dir> is a configured CMake build of HydraCore3 (-DUSE_VULKAN=ON -DCMAKE_BUILD_TYPE=Release).
#   Note: target 'hydra_cli' of this build links into HydraCore3/bin-release, only target 'hydra' is built here.
#
set -e
KS=$(realpath $1); HC=$(realpath $2); HB=$(realpath $3); KMAKE=$(realpath $4); LEVEL=$5; OUT=$(realpath -m $6)
HERE=$(dirname $(realpath $0))
SUFFIX=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['options']['-suffix'])" $KMAKE)
SHADERS=shaders$SUFFIX     # 'shaders_generated' or 'shaders_generated_swrt'

# (1) generate code and compile shaders
rm -rf $HC/deffered/$SHADERS
(cd $KS && ./cmake-build-release/kslicer $KMAKE -compact_ds $LEVEL > $OUT.kslicer.log 2>&1) || { echo "kslicer failed, see $OUT.kslicer.log"; exit 1; }
grep -q "error:" $OUT.kslicer.log && { echo "errors in $OUT.kslicer.log"; exit 1; }
grep "compact_ds:" $OUT.kslicer.log || true
(cd $HC/deffered/$SHADERS && bash build_slang.sh > $OUT.slang.log 2>&1)
NSLANG=$(ls $HC/deffered/$SHADERS/*.slang | wc -l); NSPV=$(ls $HC/deffered/$SHADERS/*.spv | wc -l)
[ "$NSLANG" = "$NSPV" ] || { echo "only $NSPV of $NSLANG shaders are compiled, see $OUT.slang.log"; exit 1; }

# (2) build hydra library and the benchmark (touch: make must rebuild generated sources)
touch $HC/deffered/DefferedShading_V1$SUFFIX*.h $HC/deffered/DefferedShading_V1$SUFFIX*.cpp
(cd $HB && make -j$(nproc) hydra > $OUT.make.log 2>&1) || { echo "build failed, see $OUT.make.log"; exit 1; }
D=$HB/CMakeFiles/hydra_cli.dir
DEFS=$(grep "^CXX_DEFINES" $D/flags.make | cut -d= -f2-)
INCS=$(grep "^CXX_INCLUDES" $D/flags.make | cut -d= -f2-)
FLAGS=$(grep "^CXX_FLAGS" $D/flags.make | cut -d= -f2- | sed 's/-Werror//')
mkdir -p $OUT/deffered
LINK=$(cat $D/link.txt | sed "s#CMakeFiles/hydra_cli.dir/main.cpp.o#$OUT/bench_rt.o#; s#-o [^ ]*hydra_cli#-o $OUT/bench_rt#")
(cd $HB && c++ $DEFS $INCS $FLAGS -w -c $HERE/bench_rt.cpp -o $OUT/bench_rt.o && eval $LINK)

# (3) shaders of this variant next to the binary
rm -rf $OUT/deffered/$SHADERS
cp -r $HC/deffered/$SHADERS $OUT/deffered/
echo "ready: $OUT/bench_rt (shaders: $OUT/deffered/$SHADERS)"
