#!/usr/bin/env python3
"""Benchmark of LiteNN implementations (experimental): inlined weights, weights in buffer (fp32 and fp16 loops) and
cooperative vectors, for networks of different size; reproduces the experiments of the paper (neural SDF and BRDF).

For every sample and hidden size: generates the header with random weights (litenn_inline_weights.py), runs kslicer
with '-nn_impl coopvec' (variants inline, f32, f16 = cooperative vectors) and '-nn_impl loops' (f16 = loops), builds
shaders and the sample, runs every variant on GPU in its own process and reads the GPU time of the kernel.
The result is a CSV file (and a plot if matplotlib is installed). In the end default headers of the samples are restored.

Run from any folder, kslicer must be built: python3 python_scripts/nn_inline_bench.py --samples sdf,brdf
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# hidden sizes of the paper: SDF 625..33665 parameters (3 hidden layers), BRDF 275..9179 parameters
SAMPLES = {
    "sdf":  {"folder": "apps/37_nn_sdf",  "header": "sdf_weights.h",  "name": "SDF",  "init": "siren",
             "dims": lambda h: [3, h, h, h, 1],    "sizes": [16, 24, 32, 48, 64, 128], "default": 16,
             "run": ["--steps", "64"]},
    "brdf": {"folder": "apps/38_nn_brdf", "header": "brdf_weights.h", "name": "BRDF", "init": "uniform",
             "dims": lambda h: [6, h, h, h, 6, 3], "sizes": [8, 16, 32, 48, 64],       "default": 8,
             "run": ["--lights", "1"]},
}

# (kslicer '-nn_impl', variant of the sample, name of the method in results)
METHODS = [("coopvec", "inline", "inline"),
           ("coopvec", "f32",    "buffer_f32"),
           ("loops",   "f16",    "buffer_f16"),
           ("coopvec", "f16",    "coopvec_f16")]


def log(msg):
    print(msg, flush=True)


def run(cmd, cwd, timeout, log_file):
    with open(log_file, "a") as f:
        f.write("\n$ " + " ".join(cmd) + "   (in " + cwd + ")\n")
        f.flush()
        try:
            res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, text=True)
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n")
            return None, "timeout"
        f.write(res.stdout)
        return res.returncode, res.stdout


def write_header(sample, hidden):
    s = SAMPLES[sample]
    cmd = [sys.executable, os.path.join(ROOT, "python_scripts", "litenn_inline_weights.py"),
           "--dims"] + [str(d) for d in s["dims"](hidden)] + ["--init", s["init"], "--name", s["name"],
           "--const", "{}_HIDDEN={}".format(s["name"], hidden), "--seed", "1",
           "--out", os.path.join(ROOT, s["folder"], s["header"])]
    subprocess.run(cmd, check=True)


def params_count(dims):
    return sum((dims[i] + 1) * dims[i + 1] for i in range(len(dims) - 1))


def build(sample, impl, args, log_file):
    """kslicer + shaders + sample; returns error message or None"""
    folder  = os.path.join(ROOT, SAMPLES[sample]["folder"])
    shaders = os.path.join(folder, "shaders_generated")
    shutil.rmtree(shaders, ignore_errors=True)
    rc, out = run([args.kslicer, os.path.join(folder, "kmake.json"), "-shaderCC", "slang", "-nn_impl", impl],
                  ROOT, args.timeout, log_file)
    if rc != 0 or "error:" in out:
        return "kslicer"
    rc, out = run(["bash", "build_slang.sh"], shaders, args.timeout, log_file)
    if rc is None or not re.search(r"all \d+ shaders compiled", out):
        return "shaders"
    build_dir = os.path.join(folder, "build")
    if not os.path.isfile(os.path.join(build_dir, "Makefile")):
        os.makedirs(build_dir, exist_ok=True)
        rc, _ = run(["cmake", "-DCMAKE_BUILD_TYPE=Release", ".."], build_dir, args.timeout, log_file)
        if rc != 0:
            return "cmake"
    rc, _ = run(["make", "-j16"], build_dir, args.timeout, log_file)
    return None if rc == 0 else "make"


def measure(sample, variant, args, log_file):
    """returns (avg_ms, min_ms, status)"""
    folder = os.path.join(ROOT, SAMPLES[sample]["folder"])
    cmd = ["./build/testapp", "--gpu", "--variant", variant, "--width", str(args.width), "--height", str(args.height),
           "--iters", str(args.iters)] + SAMPLES[sample]["run"]
    rc, out = run(cmd, folder, args.timeout, log_file)
    if rc is None:
        return None, None, "timeout"
    m = re.search(r"time\(" + variant + r"\) = ([0-9.eE+-]+) ms, min = ([0-9.eE+-]+) ms", out)
    if rc != 0 or m is None or float(m.group(1)) == 0.0:
        return None, None, "run failed"
    return float(m.group(1)), float(m.group(2)), "ok"


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log("matplotlib is not installed, no plot")
        return
    samples = sorted(set(r["sample"] for r in rows))
    fig, axes = plt.subplots(1, len(samples), figsize=(7 * len(samples), 4), squeeze=False)
    for ax, sample in zip(axes[0], samples):
        for _, _, method in METHODS:
            pts = [(r["params"], r["avg_ms"]) for r in rows if r["sample"] == sample and r["method"] == method and r["status"] == "ok"]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=method)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("parameters")
        ax.set_ylabel("GPU time, ms")
        ax.set_title(sample)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    log("plot: " + path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", default="sdf,brdf")
    parser.add_argument("--sizes",   default=None, help="hidden sizes, e.g. '16,32'; default: sizes of the paper for each sample")
    parser.add_argument("--methods", default=",".join(m[2] for m in METHODS))
    parser.add_argument("--inline-max-params", dest="inline_max", type=int, default=0,
                        help="do not try inlined weights for larger networks (0: no limit)")
    parser.add_argument("--width",   type=int, default=1920)
    parser.add_argument("--height",  type=int, default=1080)
    parser.add_argument("--iters",   type=int, default=20)
    parser.add_argument("--timeout", type=int, default=900, help="seconds for every command")
    parser.add_argument("--kslicer", default=os.path.join(ROOT, "cmake-build-release", "kslicer"))
    parser.add_argument("--out",     default=os.path.join(ROOT, "nn_inline_bench"), help="folder for results")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stamp    = time.strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(args.out, "log_" + stamp + ".txt")
    csv_path = os.path.join(args.out, "results_" + stamp + ".csv")
    methods  = args.methods.split(",")
    log("log: " + log_file)

    rows = []
    try:
        for sample in args.samples.split(","):
            sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else SAMPLES[sample]["sizes"]
            for hidden in sizes:
                params = params_count(SAMPLES[sample]["dims"](hidden))
                write_header(sample, hidden)
                for impl in ("coopvec", "loops"):
                    todo = [m for m in METHODS if m[0] == impl and m[2] in methods and
                            not (m[1] == "inline" and args.inline_max and params > args.inline_max)]
                    if not todo:
                        continue
                    log("{} hidden = {} ({} parameters), -nn_impl {}: build".format(sample, hidden, params, impl))
                    error = build(sample, impl, args, log_file)
                    for _, variant, method in todo:
                        avg, mn, status = (None, None, "build: " + error) if error else measure(sample, variant, args, log_file)
                        rows.append({"sample": sample, "hidden": hidden, "params": params, "method": method,
                                     "avg_ms": avg, "min_ms": mn, "status": status})
                        log("  {:12s} {}".format(method, "{:.4f} ms (min {:.4f})".format(avg, mn) if avg is not None else status))
                        with open(csv_path, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                            w.writeheader()
                            w.writerows(rows)
    finally:
        for sample in args.samples.split(","):  # restore default headers of the samples
            write_header(sample, SAMPLES[sample]["default"])
        log("default weights headers are restored; generated code of the samples is left from the last configuration")

    log("results: " + csv_path)
    plot(rows, csv_path.replace(".csv", ".png"))


if __name__ == "__main__":
    main()
