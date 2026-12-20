---
name: kernel-slicer
description: Write restricted C++ for kernel_slicer (kslicer), the source-to-source translator that turns an ordinary C++ class into a GPU implementation (Vulkan with Slang shaders by default, legacy GLSL, also CUDA, ISPC, WebGPU). Use whenever the user asks to implement an algorithm "with/on kernel_slicer", to port C++ code to GPU via kslicer, to write kernel1D_/kernel2D_/kernel_ functions, block expansion kernels kernelBE1D_/kernelBE2D_ (work groups with shared memory) or control functions with [[size(...)]] annotations, to choose between the IPV, RTV and BEV patterns, or to create main.cpp, CMakeLists.txt or kmake.json for a kernel_slicer sample.
---

# kernel_slicer programming skill

kernel_slicer reads **one C++ class** (the *main class*) and generates a derived class
`<MainClass>_Generated` that runs the same algorithm on the GPU. You write and debug plain
CPU C++; the translator does the port. Your job is to write the CPU code so that it fits
the patterns the translator recognizes. Code that does not fit is silently ignored or
produces broken shaders, so follow the rules below literally.

## Mental model

| Role | How it is recognized | Runs on GPU as |
|------|----------------------|----------------|
| **Kernel function** | member function whose name starts with `kernel1D_`, `kernel2D_`, `kernel3D_` (IPV), `kernelBE1D_`, `kernelBE2D_` (BEV) or `kernel_` (RTV); `kernelVS_`/`kernelPS_` are vertex/pixel shaders of the graphics pipeline | one compute shader |
| **Control function** | member function that calls at least one kernel | host code: records a Vulkan command buffer that launches the kernels in order |
| **Helper function** | any free or member function called from a kernel | copied into shader code |
| **Data members** | POD members and `std::vector<POD>` members of the main class | uniform buffer / storage buffers |

Call graph is strictly two-level: host code → control function → kernel → helpers.
- A kernel must not call another kernel.
- A control function must not call another control function.
- Both may call ordinary helper functions.

## Step 1. Choose the pattern (IPV is the default)

The pattern is chosen **per kernel by its name prefix**; one class may mix them. There are two patterns of control
functions: IPV (ordinary sequential code that calls kernels) and RTV (the code of one thread). An IPV control
function calls IPV kernels and BEV kernels (and graphics pipeline draws).

- **IPV, Image Processing Vectorization** (`kernel1D_`, `kernel2D_`, `kernel3D_`). The kernel body
  contains 1, 2 or 3 perfectly nested `for` loops; these loops *are* the thread grid. This is the
  classic "parallel for". Use it for image filters, array maps, reductions, stencils, matrix ops,
  simulations over grids, particles and nearly everything else.
- **RTV, Ray Tracing Vectorization** (`kernel_`). The kernel body has **no** thread loop; it is the
  code of one thread, identified by the special arguments `tid` (1D) or `tidX, tidY[, tidZ]`.
  The control function is also written per thread, keeps per-thread locals (the "payload") and
  passes them to kernels by pointer. Use it when every thread runs a *pipeline of stages with
  per-thread state*, often inside a loop that threads leave at different times (`break`/`return`):
  path tracing, per-ray or per-particle multi-stage processing.

**2D loop order and `-reorderLoops YX` (always for IPV images).** Write 2D kernels with `y` as the
outer loop and `x` as the inner loop, as for a row-major image on the CPU, and **always** pass the
translator option `-reorderLoops YX` (`"-reorderLoops": "YX"` in `kmake.json`). Without it the
first (outer) loop variable becomes the fastest-varying GPU thread index, so neighbouring threads
walk down a column and memory accesses are not coalesced. With it, `x` is the fast index.
Measured kernel-only GPU time on RTX 4090, 1536×2048 image (`apps/29_conv2d`):

| Kernel | without YX | with YX |
|--------|-----------|---------|
| `kernel2D_Convolve` 7×7 | 0.47 ms | 0.12 ms |
| `kernel2D_ToLDR` | 0.098 ms | 0.018 ms |

Compute-bound kernels (the ray tracer in `apps/30_metaballs`) do not change; 1D kernels are not
affected. There is no downside, so use the option in every program with 2D IPV kernels.

A bounded per-pixel loop does **not** require RTV. Ray marching or ray tracing with a fixed maximum
number of reflections fits into one IPV kernel: the bounces are an ordinary loop inside the
kernel body (`apps/30_metaballs` renders 1024×1024 with 3 reflections in about 7 ms this way).
Choose RTV only when the per-thread work should be split into separate kernels that pass
per-thread state between them, for example a long path-tracing loop with early exit.

**BEV, Block Expansion Vectorization** (`kernelBE1D_`, `kernelBE2D_`, experimental). Use it when the threads of
a work group must cooperate through shared memory: block reduction or scan, tiled matrix multiplication, a small
neural network for a batch of vectors. The kernel is a template on the block size; the outer loop runs over blocks
(one work group each), arrays of the block are shared memory, `[[parallel]]` loops are distributed over the threads
of the group. Do not use BEV for ordinary data-parallel work: IPV is simpler and as fast.

If unsure, pick IPV. Full rules and worked examples: [references/ipv.md](references/ipv.md),
[references/rtv.md](references/rtv.md), [references/bev.md](references/bev.md).

## Step 2. Class skeleton (both patterns)

```cpp
#pragma once
#include <vector>
#include <cstdint>
#include "LiteMath.h"          // HLSL-like types: float2..4, int2..4, uint2..4, float3x3, float4x4
using LiteMath::float4;        // import every LiteMath type/function you use
using LiteMath::uint;

class MyAlgo                   // the "main class"; pass its name as -mainClass
{
public:
  MyAlgo() {}
  void SetMaxSize(int w, int h);          // host-only: size member vectors BEFORE CommitDeviceData()

  // control function: virtual, pointer args annotated with size, const = input, non-const = output
  virtual void Run(int w, int h, const float4* a_in [[size("w*h")]], uint32_t* a_out [[size("w*h")]]);

  // mandatory, overridden in the generated class
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) { a_out[0] = m_time; }

protected:
  virtual void kernel2D_Stage1(int w, int h, const float4* a_in, float4* a_tmp);
  virtual void kernel2D_Stage2(int w, int h, const float4* a_tmp, uint32_t* a_out);

  std::vector<float4> m_tmp;              // every intermediate buffer is a class member
  int   m_width = 0, m_height = 0;
  float m_time  = 0.0f;
};
```

## Step 3. Control function rules

1. Every pointer argument carries a size annotation: `[[size("expr")]]` or
   `__attribute__((size("expr")))`. `expr` uses the function's own scalar arguments, e.g.
   `"a_size"`, `"w*h*4"`, `"2"`. Several arguments mean a multi-dimensional size:
   `__attribute__((size("w", "h")))`.
2. `const T*` means **input** (copied CPU→GPU). Non-const `T*` means **output** (copied GPU→CPU).
   In-out pointers are not allowed: use a separate const input and non-const output.
3. Do not declare `std::vector` (or any heap container) inside a control function. Every
   temporary buffer becomes a member vector, sized in the constructor or a setter, and is
   passed to kernels as `m_vec.data()`.
4. The body is a sequence of kernel calls, optionally inside plain `for` loops (iterations,
   ping-pong steps) with scalar arithmetic on arguments, and time measurement (rule 9).
5. Allowed service calls between kernels: `memcpy(dst, src, bytes)`,
   `std::exclusive_scan` / `std::inclusive_scan`, `std::sort`. They are replaced by GPU
   implementations.
6. No `throw`, no I/O, no allocation, no calls to other control functions.
7. Small per-call parameter arrays (filter weights, coefficients, a transform matrix list) are
   best passed as extra `const T* [[size("n")]]` arguments: they are uploaded on every call.
   Member vectors reach the GPU only through `CommitDeviceData()`, so changing them between
   calls requires another commit. If the program only **appends** to member vectors (scene
   editing, streaming), also declare `virtual void CommitAppendedData() {}` and call it instead:
   the generated version copies only the new elements and re-allocates GPU buffers only when they
   overflow (`appendGroups` in `kmake.json`, see `doc/options.md` and
   `apps/tests/064_commit_appended`). Changed old elements can be marked with
   `InvalidateAppendedData("m_vec", first)`, and small often rewritten groups listed in
   `appendRewriteGroups`. New meshes and instances of a ray tracing scene (`ISceneObject`) are
   committed the same way: `apps/tests/065_scene_append`.
8. **Class members do not flow between the control function body and kernels.** On the GPU the
   control function becomes host code that records kernel launches, and kernels see their own copy
   of the class data:
   - A member **assigned in a control function** (`m_radius = a_radius;`) is **not visible** in
     kernels launched by it: they see the value from the last `CommitDeviceData()`. Pass such
     values to kernels as **kernel arguments**.
   - A member **written by a kernel** (a reduction result, a counter) gets its new value only for
     the **following kernels** and, after the control function returns, for the **host**: it is read
     back, so host code can read `pImpl->m_summ`. Code of the control function itself between kernel
     calls (`if(m_count > 0)`, `x = m_maxValue*2`) still sees the old value; move such logic into
     a kernel.
   - Exception: an RTV control function translated as a megakernel (`-megakernel 1`) runs entirely
     on the GPU, so its body and kernels share the values. Do not rely on it in IPV code.
9. **Measure time, never print it.** A control function (and an RTV `...Block` function) stores
   the measured time in a class member; `GetExecutionTime(name, t)` returns it by function name,
   and the **host** prints it. The generated class overrides control functions, `...Block`
   functions and `GetExecutionTime` with its own Vulkan code, so a `std::cout` inside a control
   function is either dropped or prints a CPU-side time of almost zero for the GPU version, while
   the generated `GetExecutionTime` returns the real GPU time for the same name.

   ```cpp
   void MyAlgo::Run(int w, int h, const float4* a_in, uint32_t* a_out)
   {
     auto start = std::chrono::high_resolution_clock::now();
     kernel2D_Stage1(w, h, a_in, m_tmp.data());
     kernel2D_Stage2(w, h, m_tmp.data(), a_out);
     m_timeRun = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start).count()/1000.f;
   }

   void MyAlgo::GetExecutionTime(const char* a_funcName, float a_out[4]) // one member per control function
   {
     a_out[0] = a_out[1] = a_out[2] = a_out[3] = 0.0f;                    // [exec, copy to GPU, copy from GPU, overhead] in ms
     if(std::string(a_funcName) == "Run" || std::string(a_funcName) == "RunBlock")
       a_out[0] = m_timeRun;
   }

   // host code, works the same for the CPU class and the generated GPU class
   pImpl->Run(w, h, in.data(), out.data());
   float t[4];
   pImpl->GetExecutionTime("Run", t);
   std::cout << "Run(exec) = " << t[0] << " ms, Run(copy) = " << t[1] + t[2] << " ms" << std::endl;
   ```

## Step 4. Kernel and helper code rules

Which features and C++ constructs each back end supports, with tests that show them, is listed in
`doc/features.md`. Before relying on a feature check its mark for the target back end. List the
features the program needs in `kmake.json` (`"requireFeatures": ["scan", "hash_map"]`): kslicer
then fails with a clear error instead of producing broken shaders on a back end without them.

**Allowed**
- Arithmetic, `if`/`switch`, inner (non-thread) `for`/`while` loops with bounded trip counts,
  including `break` out of an inner loop.
- `bool` locals, and locals declared without an initializer and assigned in `if`/`else` branches.
- `const` member helper functions that read POD and `std::vector` members, with a class member
  or a `static constexpr` class constant as the loop bound.
- LiteMath types and functions: `dot`, `cross`, `normalize`, `length`, `clamp`, `min`, `max`,
  `lerp`, `to_float3`, `make_float4`, matrix × vector, etc.; `std::min`, `std::max`, `std::abs`,
  `std::sqrt`, `std::exp`, `std::log`, `std::pow`, `std::sin`, `std::floor`, ... Only what
  `TINYSTL/cmath` declares works in `std::` form: there is **no `std::fabs`**, use `std::abs`.
- Reading any POD member and any `std::vector` member (`m_vec[i]`, `m_vec.size()`,
  `m_vec.capacity()`, `m_vec.data()`).
- `m_vec.push_back(x)` and `m_vec.resize(0)` on member vectors (capacity must be reserved on the
  host beforehand).
- Calling non-kernel member functions and free `inline`/`static` functions.
- `#pragma omp parallel for` on the outer thread loop: it speeds up the CPU version and the
  translator ignores it.
- Small fixed-size local arrays; mark large ones `[[threadlocal]] float tmp[64];`.
- Structs of POD fields, constants via `constexpr` / `static constexpr` / `#define`.
- Member functions of such structs (Slang back end): `const` methods, methods that modify fields
  (emitted as `[mutating]`), `static` methods, constructors with initializer lists (`__init`), and
  methods defined outside the struct. Fields of 8/16-bit types (`uint16_t`, `half`, `uint8_t`) in
  buffers or UBO are detected automatically and the 8/16-bit storage features are requested.
- IPV, Slang back end: local variables declared before the loop (and between loops) are shared by
  all threads; the translator places them to UBO as `<KernelName>_<var>` (kernel name without the
  `kernel1D_` prefix): `const float inv = 1.0f/a_gamma; for(...) a_out[i] = a_in[i]*inv;`.
- IPV, Slang back end: several consecutive top-level loops in one kernel. Each loop becomes a
  separate GPU pass (`<Kernel>_Part1`, ...), the code between loops runs single-threaded before the
  next loop, and the passes are executed in order with barriers. A loop bound may be a member set in
  the code before the loop (indirect dispatch): `m_count = a_size/2; for(i...; i<m_count; ...)`.
- Atomics: `LiteMath::InterlockedAdd(a_out[idx], value)` for `int`/`uint`/`float`, and
  `LiteMath::InterlockedAdd3f(a_out, offset, float3)` (each channel atomic separately).
  Float atomics need `shaderBufferFloat32AtomicAdd` on the GPU (absent, for example, on AMD RDNA2
  with RADV). For portable code emulate them with a CAS loop via `-atomicf_emul` (Slang only):

  | Value | Implementation | Use |
  |-------|----------------|-----|
  | `0` (default) | hardware float atomics, the feature is requested | only if every target GPU has it |
  | `1` or `2` (same) | CAS on a `uint` view of the same buffer (`a_out_asUint`, declared at the same binding) | portable code |

  `1` and `2` generate identical code (the former `spirv_asm` pointer-cast implementation of `1`
  was removed: it crashed `vkCreateComputePipelines` on NVIDIA). The emulation emits only ordinary
  `InterlockedCompareExchange` on `uint`. It covers `InterlockedAdd(a_out[i], v)`,
  `InterlockedAdd(m_vec[i].field, v)`, `InterlockedAdd3f`, `ReduceAdd<float>` and `+=` on float values
  of `std::unordered_map`. Any other float atomic target gets a translator warning and uses hardware
  float atomics there (`shaderBufferFloat32AtomicAdd` is then requested). Configs:
  `apps/tests/042_atomic_add_float/kmake_{hw,emul,emul2}.json`.
- Small neural networks per thread (Slang only, NVIDIA GPUs with `VK_NV_cooperative_vector`):
  `LiteNN::LinearForward`, `LinearForward_ReLU`, `ReLU`, `LeakyReLU` from `apps/LiteMathAux/neural.h`
  (add `../../LiteMathAux` to `includeIgnore`). Weights of all layers are one `std::vector<half>` member
  packed on the host with `LiteNN::AppendLayer`, activations are local `float` arrays, layer sizes
  must be compile-time constants. For speed, never write elements of activation arrays: use them only
  in these functions (activation via `LiteNN::LeakyReLU`/`ReLU`, not a hand-written loop), read
  elements `a[i]` and pass them to helper functions with parameters `float p[N]` used in the same way.
  Then on GPU they become fp16 cooperative vectors and a chain of layers runs as fast as
  `MLPForward4LeakyReLU` (2.2x faster than with arrays, test 112). The input array filled by
  `input[j] = ...` stays an array, that is fine.
  The kslicer log lists such arrays (`[LiteNN]: 'a' ... is a cooperative vector`) and why others are not. A layer is given either by offsets (`LinearForward(m_weights.data(),
  matOffs, biasOffs, in, inDim, out, outDim)`, row-major on GPU) or, preferably, by a table
  `std::vector<LiteNN::Layer> m_layers` (`LinearForward(m_weights.data(), m_layers[i], in, inDim, out,
  outDim)`): the generated `CommitDeviceData()` then repacks matrices to the `InferencingOptimal`
  layout and uploads the table with GPU offsets, so kernels must take offsets only from the table.
  GPU computes in fp16 and the CPU version reproduces the rounding, results differ by about 1 ulp of
  half. Examples: `apps/tests/071_nn_mlp`, `072_nn_multi_net`, `073_nn_layer_table`, `112_nn_layer_chain`.

**Forbidden inside kernels and helpers**
- Calling another kernel; recursion; virtual calls (except the special advanced samples).
- Local `std::vector`, `std::string`, `new`/`malloc`, `std::function`, lambdas with captures,
  exceptions, `printf`/`std::cout`/file I/O.
- Pointer class members (`float* m_ptr` is ignored by the translator), nested containers
  (`std::vector` inside a struct stored in the main class), comparing pointers with `nullptr`.
- `double`, unless you know the device supports it; write float literals as `1.0f`.
- Class members or kernel arguments directly inside a `std::` call (`std::max(m_val, x)`) were
  truncated by older translator versions (`m_val` became `ubo[0`); fixed in October 2026. If you
  must support an older kslicer, copy them to a local first.

**Data layout**
- Prefer `float4` over `float3` inside structs and buffers; keep struct sizes a multiple of 16
  bytes when they contain vector types, adding padding fields if needed (translator warning A1).
- Keep the host pointer for `float4*` data 16-byte aligned.

## Step 5. Host code and build

Summary; the full templates are in [references/host_and_build.md](references/host_and_build.md).

```cpp
std::shared_ptr<MyAlgo> CreateMyAlgo_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures MyAlgo_Generated_ListRequiredDeviceFeatures();
...
std::shared_ptr<MyAlgo> pImpl = onGPU ? CreateMyAlgo_Generated(ctx, w*h) : std::make_shared<MyAlgo>();
pImpl->SetMaxSize(w, h);        // resize/reserve member vectors first
pImpl->CommitDeviceData();      // then upload class data to GPU
pImpl->Run(w, h, in.data(), out.data());
```

- If the constructor has arguments, they come first in the factory:
  `CreateMyAlgo_Generated(ctorArg1, ..., ctx, maxThreads)`.
- `a_maxThreadsGenerated` is the largest thread count any kernel will use.
- For RTV, the host calls the `...Block` function, not the per-thread one.
- Generated files are named after the **source file**: `conv2d.cpp` gives `conv2d_generated.h`,
  `conv2d_generated.cpp`, `conv2d_generated_ds.cpp`, `conv2d_generated_init.cpp` and the
  folder `shaders_generated/`. Class and factory names come from the **class** name.
- Kernel-only GPU time: translate with `-timestamps 1` and call
  `GetExecutionTime("kernel2D_Name", t)`: `t[0]` = average, `t[1]` = min, `t[2]` = max over calls.
  `GetExecutionTime("ControlFunction", t)` gives CPU-measured submit+wait time in `t[0]` and copy
  times in `t[1]`, `t[2]`; use kernel names when comparing kernel performance.
  Kernels merged into an RTV megakernel are reported under `"<ControlFunction>Mega"`.
  A kernel that was never launched returns zeros.
- After every kslicer run, recompile the shaders (`shaders_generated/build_slang.sh`) and
  rebuild the application.

Translate with kslicer from the repository root (elsewhere add `-selfdir <repo root>`):

```bash
./cmake-build-release/kslicer apps/my_app/my_algo.cpp -mainClass MyAlgo \
  -stdlibfolder TINYSTL -Iapps/LiteMath ignore -Iapps/LiteMathAux ignore -ITINYSTL ignore \
  -shaderCC slang -reorderLoops YX -DKERNEL_SLICER -v
cd apps/my_app/shaders_generated && bash build_slang.sh   # slangc -> *.spv
```

Always pass `-shaderCC slang`. It is the current back end; `glsl` is legacy (its script is
`build.sh`), and the built-in default is the even older clspv.

## Step 6. Workflow for a new task

1. Restate the algorithm as a sequence of data-parallel passes. Every pass is one kernel.
   Every "for each element, then for each element again" becomes two kernels.
2. Pick IPV or RTV.
3. Write the header: main class, control function(s) with size annotations, kernels,
   member vectors for all intermediates, `CommitDeviceData`, `GetExecutionTime`.
4. Write kernels, helpers and control functions in one `.cpp` (the file passed to kslicer).
5. Write `main.cpp` with a `--gpu` switch that selects CPU or generated implementation, and a
   `--compare` mode that creates both implementations in one process, runs the same inputs
   and reports the difference. Return a non-zero exit code on mismatch. Choose the metric by
   the kind of algorithm:
   - Direct arithmetic such as filters or maps: maximum relative difference, typically about
     1e-7; use a tolerance such as 1e-4.
   - Ray marching, root finding and other threshold-sensitive code: a few pixels on silhouettes
     can differ strongly because of the last float bit. Count pixels that differ by more than
     2/255 and require their share to stay small, for example below 0.5%.
   - Sum reductions over millions of elements: the GPU adds in a different order, so compare
     with a relative tolerance of about 1e-3, not bit for bit.
6. Write `CMakeLists.txt` (and optionally `kmake.json`) from the template.
7. Build and run the CPU version first (`cmake -DUSE_VULKAN=OFF`, the generated files are not
   needed). Then run kslicer, compile shaders, build and run `--compare`.
8. kslicer returns a non-zero exit code when it reports an error (older versions always returned
   0), but many problems are not reported as errors. Check two places: its log for `error:`,
   and the output of `build_slang.sh`, where a pattern violation often surfaces only as a
   compile error in a generated shader. A failed shader leaves no `.spv`, and the application
   then fails at start with `can't open file shaders_generated/....spv`.

## Pre-delivery checklist

- [ ] Kernel names have exactly one prefix: `kernel1D_`/`kernel2D_`/`kernel3D_` (IPV) or `kernel_` (RTV).
- [ ] IPV: the number of nested thread loops equals the `ND` in the name; loops are perfectly
      nested with nothing between them; several consecutive loop nests in one kernel are allowed
      only with the Slang back end (each becomes a separate GPU pass).
- [ ] IPV 2D kernels: `y` outer, `x` inner, and `-reorderLoops YX` is set in `kmake.json` or on
      the command line.
- [ ] IPV: every thread-loop bound is a plain kernel argument or class member. An expression
      such as `i < w*h` is accepted silently but produces uncompilable shaders.
- [ ] IPV: code before, between and after the loop nests only initializes/finalizes members,
      declares shared locals or writes single values (it runs once, not per thread).
- [ ] RTV: first kernel arguments are `tid` or `tidX, tidY`; no thread loop in the body;
      a `...Block(..., uint a_passesNum)` virtual function exists for each RTV control function.
- [ ] No kernel calls a kernel; no control function calls a control function.
- [ ] Every control-function pointer has `[[size(...)]]`; inputs are `const`; no in-out pointers.
- [ ] No member is assigned in a control function to pass a value to a kernel (use kernel
      arguments), and no control function code reads a member written by a kernel it launched.
- [ ] No `std::vector` declared inside control functions or kernels; all buffers are members
      sized before `CommitDeviceData()`.
- [ ] Only LiteMath vector types; `using LiteMath::...` for each one used.
- [ ] `CommitDeviceData()` and `GetExecutionTime()` are declared virtual in the class.
- [ ] Control and `...Block` functions store their time in members returned by `GetExecutionTime`
      by function name; nothing is printed inside them, timings are printed by the host.
- [ ] No I/O, exceptions, allocation, recursion or pointer members in GPU-side code.
- [ ] `std::` math calls exist in `TINYSTL/cmath` (no `std::fabs`, `std::fmin`, `std::fmax`).
- [ ] `kmake.json`, if any, sets `wgSize` only for named kernels, never a 2D size under `"default"`.
- [ ] Float atomics (`InterlockedAdd` on float, `InterlockedAdd3f`, `ReduceAdd<float>`): `"-atomicf_emul" : 2`
      (or `1`, the same) unless every target GPU has `shaderBufferFloat32AtomicAdd`; no translator warning
      about a float atomic target falling back to hardware atomics.
- [ ] kslicer log has no `error:`; `build_slang.sh` compiled every shader; `--compare` passes.

Common mistakes with corrected versions: [references/pitfalls.md](references/pitfalls.md).

## Reference samples in this repository

Look only at the hand-written files (`main.cpp`, `test_class.h`, `test_class.cpp` or equivalent).
Files with `_generated`, `_gpu`, `_ispc` suffixes and `shaders_*` folders are translator output.

| Topic | Sample |
|-------|--------|
| Minimal IPV, reduction to a member | `apps/04_array_summ` |
| **Complete verified IPV app**: 2D/separable convolution 3×3–7×7, reduction, kmake.json, `--compare` | `apps/29_conv2d` |
| **Ray tracing in IPV style** (no RTV): metaballs, reflections, shadows, auto exposure; VS Code configs | `apps/30_metaballs` |
| Multi-kernel image pipeline, member buffers | `apps/05_filter_bloom_good`, `apps/24_reinhard_tm` |
| `push_back` into a member vector, `memcpy` in control function | `apps/08_push_back_red_pixels` |
| Iterative solver, loops of kernel calls | `apps/19_simple_2d_cfd_solver` |
| Textures (`Image2D`, sampler) | `apps/14_filter_bloom_textures`, `apps/tests/006_combined_image_sampler` |
| RTV path tracer | `apps/02_spheresStupidPt`, `apps/03_spheresStupidPt_loopBreak`, `apps/07_simple_pt` |
| Same algorithm in IPV and RTV side by side | `apps/tests/051_saxpy_ipv_rtv` |
| Reductions (min/max/sum), bounding box | `apps/tests/003_reduction`, `apps/tests/004_setter` |
| Atomics, `ReduceAdd`, float atomics emulation (`kmake_hw/emul/emul2.json`) | `apps/tests/041_atomic_add_int`, `042_atomic_add_float`, `045_reduce_add`, `054_random_add` |
| Scan and sort service calls | `apps/tests/023_prefix_summ`, `apps/tests/025_sort_v1` |
| `[[threadlocal]]` arrays | `apps/tests/033_threadlocal_array_v1` |
| `[[kslicer::setter]]` | `apps/tests/004_setter` |
| BEV: block reduction and scan of millions of elements | `apps/tests/092_bev_block_reduce`, `apps/tests/093_bev_block_scan` |
| BEV: tiled GEMM, 1D and 2D blocks (with naive IPV GEMM for comparison) | `apps/tests/094_bev_tiled_gemm`, `apps/tests/096_bev_tiled_gemm_2d` |
| BEV: MLP for a batch of vectors, `LiteNN::LinearForwardBlock`, `-coop_matrix 1` | `apps/tests/095_bev_mlp_batch` |
| BEV: histogram, atomics in shared memory and in buffers | `apps/tests/097_bev_histogram` |
