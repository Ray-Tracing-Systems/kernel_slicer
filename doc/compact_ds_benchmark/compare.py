#!/usr/bin/env python3
"""Prints time of variant B relative to variant A for every mode from csv of bench_rt (medians over rounds)."""
import csv, statistics, sys
from collections import defaultdict

path, nameA, nameB = sys.argv[1:4]
times = defaultdict(list)                 # (variant, mode) -> median ms/frame of each round
for row in csv.reader(open(path)):
    times[(row[0], row[1])].append(float(row[2]))

modes = []
for (variant, mode) in times:
    if mode not in modes:
        modes.append(mode)

print(f"{'mode':18s} {nameA + ' ms':>12s} {nameB + ' ms':>12s} {'B/A-1':>8s}   rounds A | rounds B")
for mode in modes:
    a, b = times.get((nameA, mode)), times.get((nameB, mode))
    if not a or not b:
        continue
    ma, mb = statistics.median(a), statistics.median(b)
    fmt = lambda xs: ",".join(f"{x:.2f}" for x in xs)
    print(f"{mode:18s} {ma:12.3f} {mb:12.3f} {(mb/ma - 1)*100:+7.2f}%   {fmt(a)} | {fmt(b)}")
