#!/bin/bash
# Runs benchmark of two variants (prepared by prepare_variant.sh) in alternating rounds and prints the comparison.
#
# usage: run_compare.sh <variant_dir_A> <variant_dir_B> <scene.xml> <rounds> [bench_rt options, e.g. -swrt 1 -modes rt_shadows,pathtrace]
#
A=$(realpath $1); B=$(realpath $2); SCENE=$(realpath $3); ROUNDS=$4; shift 4
HERE=$(dirname $(realpath $0))
CSV=$(realpath -m compact_ds_$(basename $A)_vs_$(basename $B).csv); rm -f $CSV
for r in $(seq 1 $ROUNDS); do
  for V in $A $B; do
    (cd $V && ./bench_rt -in $SCENE -width 1920 -height 1080 -frames 50 -series 5 -out $V/z -csv $CSV -tag $(basename $V) "$@" > $V/bench.log 2>&1) \
      || { echo "bench_rt failed in $V, see $V/bench.log"; exit 1; }
    echo "round $r: $(basename $V) done"
  done
done
python3 $HERE/compare.py $CSV $(basename $A) $(basename $B)
