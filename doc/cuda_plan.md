# CUDA back end: plan

Status of 2026-12-21 (kslicer `5ac5cb4c`, CUDA 12.9, RTX 4090, driver 580). The goal: the CUDA back end
(`-shaderCC cuda`) at the level of the ISPC back end — regular tests pass on CUDA in `ktest`, the CUDA column of
[features.md](features.md) is filled with results. Ray tracing through OptiX, RTV megakernel/wavefront and the graphics
pipeline on a software rasterizer are separate stages at the end.

## Target design

Decisions of 2026-12-21:

- **LiteMath.h is not changed** (it stays simple and independent of CUDA). Everything for CUDA is in
  `extended/LiteMathCU.h`, which `LiteMath.h` includes under `CUDA_MATH`.
- **`CUDA_MATH` is defined for all files of a project which uses CUDA**, so every LiteMath type has one definition in
  the whole program (host compiler and nvcc).
- **`LiteMathCU.h` is generated from the same template as `LiteMath.h`** by the generator of the branch `dev` of
  `msu-graphics-group/LiteMath` (`dev`: generator; `main`: generated files, also the submodule `apps/LiteMath`).
- **Host code and device code are in separate files, as in the ISPC back end.** Only kernels are compiled by nvcc.
- **The old `LiteMathCU.h` is replaced** (not kept for a transition period).
- **Alignment of `LiteMathCU.h` is the one of CUDA built-in types**: generated code must work together with code
  written in CUDA in other projects. The Vulkan back end follows the host layout (stage 5), so Vulkan and CUDA classes
  can be used in one program.

Why the last point is needed: CUDA built-in types (`vector_types.h`) cannot get constructors and methods, so user code
cannot use them. LiteMath types with constructors are other types, and nvcc puts `::float4` of CUDA into every `.cu`, so
with `using namespace LiteMath;` of user headers every `float4` is ambiguous there. Generated code avoids it with
`using LiteMath::float4;` inside its own namespace; user headers cannot, so they are compiled by the host compiler only.

### LiteMathCU.h

The same types in namespace `LiteMath` with the same constructors, methods and functions as in `LiteMath.h`:

- every function is `LM_HD` (`__host__ __device__` under nvcc/hipcc, empty under the host compiler, which sees no CUDA
  headers);
- vector types have the alignment of CUDA built-in types (`float2/int2/uint2`: 8; `float4/int4/uint4/double2/double4`:
  16; `ushort4`: 8; `uchar4`: 4): structs with LiteMath types have the same layout as structs written with CUDA types,
  so buffers can be shared with existing CUDA code, and `float4` is loaded by one 128-bit instruction.
  `LITEMATH_CU_PLAIN_LAYOUT` gives the layout of `LiteMath.h` instead;
- `LiteMath::to_cuda()` / `from_cuda()` convert to and from CUDA types in `.cu` files;
- the generator writes `LiteMath.h` and `extended/LiteMathCU.h` from one template (flag `CUDA`, `{{HD}}` before
  `inline`, `{{Test.CudaAlign}}` before vector types); `LiteMath.h` stays byte-identical.

### Generated files (for class `Sim`, suffix `_Generated`)

| File | Compiler | Contents |
|------|----------|----------|
| `kslicer_cuda_rt.h/.cu` | host / nvcc | common for all classes (copied from `templates_cuda`): memory, copies, streams, graphs (stream capture), events with opaque handles, so the host code includes no CUDA headers |
| `<name>_generated_cuda_kernels.h` | both | interface: copies of used structs, of free functions and of the UBO in namespace `Sim_Generated_DEV` with `using LiteMath::float4; ...`; declarations of launch functions `Launch_<kernel>(stream, sizeX, sizeY, sizeZ, args)` |
| `<name>_generated_cuda.cu` | nvcc | kernels (code of `kernel*_` as it is: LiteMath constructors and functions work on device) and launch functions |
| `<name>_generated_cuda.h/.cpp` | host | `Sim_Generated : Sim`: device buffers of members, `CommitDeviceData`, `UpdatePlainMembers` (UBO through pinned staging), control functions for CPU pointers and `<Func>Cmd(stream, ...)` for device pointers; `static_assert` that copies of structs have the layout of user structs |

`_cuda` is not added if the suffix already ends with it (app 05: `-suffix _CUDA`). The UBO on device is a
`__device__ UniformBufferObjectData* ubo` (a `__device__` global of a struct with LiteMath members is not allowed, they
have constructors); the small kernel `kslicer_SetContext`, launched into the stream by `<Func>Cmd`, sets it to the UBO
of the object, so stream capture records it too. Limitation: two objects of one class must not run at the same time in
different streams.

CUDA Graphs: `<Func>Cmd(stream, ...)` only puts copies and launches into the stream (as `<Func>Cmd(VkCommandBuffer)` in
Vulkan), so `BeginCapture(stream); sim->StepCmd(stream, ...); graph = EndCapture(stream);` makes a graph of the control
function, `LaunchGraph` runs it asynchronously. Plain members are copied from pinned staging by a copy node, so changing
them between launches works. Host-side branches and loops of a control function are fixed at capture time, as in Vulkan
command buffers (CUDA 12.4+ conditional nodes can go further).

### Prototype

`other/cuda_proto/` (local, not in the repository): generated `LiteMath.h`/`LiteMathCU.h` with the
patch of the `dev` template, and one class written by hand as kslicer would generate it. Results (RTX 4090):

- layout of `{float; float4; float2; float3}`: 64/16/32/40 bytes (size/offsets) on the host and in a kernel;
- CPU vs GPU, 100 steps of 100000 particles: max abs diff 3.8e-6; graph vs direct launches: bit-exact;
- one step of 3 small kernels + UBO copy: 38.7 us with a wait per step, 7.7 us launches into a stream, 6.6 us graph;
- old CUDA kernels (CUDA types, `make_float4`) read buffers of the generated class: correct; with
  `LITEMATH_CU_PLAIN_LAYOUT` they read out of the buffer;
- unit tests of LiteMath with `-DCUDA_MATH` on the host: the same results as with `LiteMath.h` (179 of 183; the 4
  `cstcnv` tests fail with `LiteMath.h` too); `compute-sanitizer`: 0 errors.

Found on the way: `LiteMath::ushort2` had `uint64_t` in its union, so it was 8 bytes with alignment 8 (CUDA `ushort2`
and `u16vec2`: 4 bytes) — fixed in stage 0; `Image2d.h/.cpp` contained `#ifndef CUDA_MATH` workarounds for the old
`LiteMathCU.h` which must be removed; `CMAKE_CUDA_ARCHITECTURES` set after `project()` is ignored, and
`CMAKE_CUDA_ARCHITECTURES all` (in `tests_common.cmake`) does not compile CCCL of CUDA 12.9.

## Current state (ktest of 2026-12-24, after stage 9)

Every test and sample has a `cuda` variant in its `ktest.json` (except setters, deprecated, and the graphics pipeline,
stage 10); 29 of them also have a `cuda_async` variant (`-cuda_async 1`), app 18 and 065 also `cuda_hw` (OptiX), 019 also
`cuda_cs` (software ray tracing); the CUDA variants of RTV tests run both `-megakernel 0` and `1`:
`python3 ktest.py -b cuda -s all` gives **172 OK (13 WARN, the same as Vulkan), 14 SKIP** (7 tests in two modes), no
failures (after stage 3: 57 OK, 69 SKIP; after stage 4b: 118 OK, 31 SKIP; after stage 6: 130 OK, 25 SKIP; after stage 8:
136 OK, 22 SKIP; after the wavefront part of stage 9: 152 OK, 7 SKIP); `compute-sanitizer`: 0 errors (memcheck; racecheck for the reductions 003, 102, app 09; textures: 066,
007, 115; ray tracing: 046, 065, app 18, OptiX: app 18; RTV, both modes: 018, 019, 051, 067, apps 03, 07, 20, 21; initcheck: apps 03,
20 wavefront).
Skipped variants, by the first error (the reason is in their `"skip"`):

| # | Cause | Tests |
|---|-------|-------|
| C7 | virtual functions get a pointer to the main class (`const TestClass* pStorage`, `TestClass` is undefined in kernels) or to the composed class (`BFRayTrace* pData` of custom primitives); a virtual function which calls a virtual function of another object (app 10: `GetColor()` of `EmissiveMaterial::SampleAndEvalBxDF` goes through the table of the host: illegal instruction) | 035-038, apps 10, 13, 26 |

App 36 (graphics pipeline, stage 10) has no `cuda` variant.

Fixed in stage 4 (2026-12-22):

- C4: locals of IPV kernels declared before the loop are placed into the UBO (`ubo->Kernel_x`, the code is shared with
  Slang: `RewriteLocalVarsInUBO`, `LocalVarInUBOAccess`); a kernel of several loops calls the launches of all its parts
  (062, 063, 109).
- C15: shared memory of reductions is initialized with `static_cast<T>(init)`; per-component `atomicAdd/Min/Max` for
  LiteMath vectors; reduction to elements of member arrays writes all elements; `WarpReduce*` for any type, with
  `__syncwarp()` (no lockstep since Volta); `localId` of 2D kernels in the templates was `threadIdx.x + W*blockIdx.y`,
  now `threadIdx.y` as in the rewritten code (003, 102, app 09).
- `a = LiteMath::min(a, b)` in a kernel was rewritten as `operator=(...)` (the `::` of the arguments was taken for a
  qualified call) (109).
- C13: constant arrays of the class are copied with their size, as `static KSLICER_DEV const T name[N]` (020).
- C16: for functions of the C++ math library which LiteMath has only in vector versions (`floor`, `ceil`, ...), the
  kernels header adds `using std::floor;` after `using LiteMath::floor;` (app 30, app 27).
- C17: methods defined out of the struct are copied after the struct as `KSLICER_DEV inline` (061).
- C5: `std::exclusive_scan`, `std::inclusive_scan` (sum, with or without an initial value) and `std::sort` (a lambda
  without captures or `operator<`) of control functions become launch functions of the `.cu` on CUB
  (`DeviceScan`, `DeviceMergeSort`: stable, any type and comparator; temporary memory by `MallocAsync`/`FreeAsync`, so
  it can be captured into a graph); HIP: `hipcub`. Checked on 53 sizes up to 16M elements (random, 0, 1, 255-257,
  1023-1025, 65535-65537): equal to `std::*_scan` and `std::stable_sort` (023-026).
- C14: block expansion kernels: one CUDA block per iteration of the loop of blocks (`grid` = sizes of that loop),
  thread indices from `blockIdx`, shared arrays as `__shared__`, the body of `RewriteBEBody` with `__syncthreads()`;
  the call `kernelBE1D_X<BLOCK_SIZE>(...)` of a control function goes to the method of the generated class and gives
  the block size (030, 092-094, 096, 097; memcheck, racecheck, synccheck: 0 errors, 10 runs of each primitive).
- H: CUDA versions of the hand-written host code: `test_class_gpu_for_cuda.cpp` in 002 and app 06, `#ifdef USE_CUDA`
  in `test_class_gpu.cpp` of app 19 and in `main.cpp` of 064 (the visualization of app 06 is not built with CUDA). They
  call `<Func>Cmd(stream, devicePointers)` as the Vulkan code calls `<Func>Cmd(commandBuffer, ...)`.
- `CommitAppendedData()` for CUDA (064): appended (and `InvalidateAppendedData`) elements only, groups of `appendGroups`
  are re-allocated together with reserve (`SetAppendGrowFactor`), `GetAppendGroupReallocCount`, `GetAppendGpuCapacity`;
  as in Vulkan.
- A class with only the implicit constructor got no constructor in the generated class, so `InitCUDA()` was not called
  (crash in `CommitDeviceData`, 002): the default constructor and `Create<Class><Suffix>()` are generated for it.
- C11: `std::unordered_map` members are `kslicer_cuda::device_hash_map<Key,X>` (`kslicer_cuda_rt.h`), the slots and
  the hashing of Vulkan (open addressing, keys as `key ^ sentinel`, garbage slot, `m_overflow` with the warning of Vulkan);
  it has the interface of `std::unordered_map` (`find`, `end`, `count`, `contains`, `at`, `operator[]`, `size`, `empty`;
  the iterator is a pointer to slot), so kernels use it as it is; only `m[k] += v`, `m[k] -= v`, `m[k]++`, `m[k]--`
  (also of a field, `m[k].val.x += v`) become `atomicAdd` (the old or the new value, as the expression needs it) and
  `it->first` becomes `it->first()`; `m.clear()` of a control function is `kslicer_cuda::ClearHashMap` (memset in the
  stream). No aggregation of updates in a warp (Slang does it with subgroups). Checked with up to 16M keys (4M unique),
  10 runs: correct; memcheck, racecheck: 0 errors (055, 056).
- C8: `half_float::half` of `half.hpp` is host only, so `LiteMathCU.h` (with `HALFFLOAT`) has its own 2 byte
  `LiteMath::half` with the interface of `half_float::half` (explicit constructor from float, `operator float`,
  arithmetic in float rounded to half); conversions are `cvt.rn.f16.f32` / `cvt.f32.f16` on the device, `_Float16` on
  HIP, a software version on the host. All 2^32 floats: bit-exact with `half.hpp` and between host and device; 4M
  random `+ - * /`: the same as `half.hpp` (LiteMath dev 59ad5d2, main c21a1ef; 022, 053, 070).
- C7 (all but the pointer to the main class in virtual functions):
  - virtual functions hierarchies (**experimental**, decision of the user of 2026-12-22: `virtual_func` is 🧪 for CUDA in
    `features.md`): kernels get copies of the interface and of the implementations with `virtual` (so the
    layout is the layout of the host, with the pointer to the table of virtual functions); `p->Func(x)` becomes
    `<Interface>_Func(p, x)` of the kernels header, which selects the implementation by `m_tag` (as GLSL) and calls it
    directly (`static_cast<const Circle*>(p)->Circle::Func(x)`), since the table of the host can not be used on the
    device. A vector of pointers to objects of different size (level 2) is copied by the host to one buffer, the vector
    on the device gets device pointers; `static_assert` on sizes of the copies (069, app 27);
  - `-with_buffer_reference` does nothing on CUDA (vectors are device pointers), `all_references` is not added (039);
  - composition: vectors of the composed implementation are in the UBO (`ubo->m_pImpl_vec`), the host class takes them
    from `pUnderlyingImpl` (`UpdatePrefixPointers()` of `CommitDeviceData()`), `m_pImpl->Func(x)` and `Func(x)` inside
    the implementation become `m_pImpl_Func(x)`; 018, 099, 100 stop at RTV (C2) now.
- C12: kernels call the functions of `apps/LiteMathAux/neural.h` themselves: they are `LM_HD` (`__host__ __device__`), the
  kernels header includes `neural.h` and has using-declarations of `LiteNN` names; on the device `LinearForward` does not
  copy the input to a local array of 1024 floats (the same result). `HALFFLOAT` of `neural.h` gets to the kernels header
  though its folder is in `includeIgnore`; calls keep explicit template arguments (`MLPForward4LeakyReLU<6, 32, 3>`);
  the table of layers is `device_vector<LiteNN::Layer>`, weights and layers are uploaded as they are (no repacking, as the
  CPU). `LinearForwardBlock` of block expansion is the loop of Slang without `-coop_matrix` (shared
  `BELinearForwardBlockLoop`). No cooperative vectors or tensor cores (071-073, 095, 104, 105, 112).

C3 of the previous triage: 032 was a functional cast `unsigned int(x)` of the thread index (fixed: `static_cast`), 057
is C2, 004 and 005 are setters (deprecated, see below).

**Setters are deprecated** (decision of 2026-12-22): `[[kslicer::setter]]` is not supported on any back end, Vulkan
included; kslicer prints a warning, the code and the tests 004, 005 will be removed.

## Next steps (where to continue)

0. Stage 10 (graphics pipeline), plan agreed 2026-12-24: steps 10.4.1 (prototype), 10.4.2 (translator, templates;
   080, 081, 113, 103), 10.4.3 (083, 084, 085, 086, 087), 10.4.4 (apps 31-36) and 10.4.5 (sanitizers, ordering on
   large inputs) are done. Left: 10.4.6 (optimizations) only if needed: CUDA is slower than Vulkan on small triangles
   and on large full screen triangles (app 34, see Progress); `gp_resize` (`ResizeGraphicsTargets()`) and
   `gp_raw_uint4` (test 082, not in this branch) on CUDA are not done.
1. HydraCore3 on CUDA works in both RTV modes (2026-12-24, see Progress; report in HydraCore3
   `profiling_results/cuda/`). Its real-time modes need the graphics pipeline (stage 10): the CUDA configs define
   `DISABLE_RASTERIZATION`. Stage 9 (RTV wavefront and megakernel) is done:
   018, 019, 051, 057, 067, 099, 100, apps 01-03, 07, 16, 17, 20, 21 in both modes. Left for later: custom primitives with OptiX (intersection programs, 046 `kmake_rq.json`), motion blur, C7 (apps 10,
   13, 26, 035-038; virtual functions are experimental: ask the user before working on them). The ray tracing part of
   app 36 goes with its graphics pipeline (stage 10). Stage 4b is not checked on CUDA 11 and with HIP, neither is
   installed here; stage 5 item 3 only by demand. After each fix: remove the `"skip"` of its variants, update the CUDA
   column of `features.md`.
2. Check: `python3 ktest.py -b cuda -s all` (now 204 OK of them 13 WARN, 14 SKIP; `--variant '^cuda$'` or `cuda_async` for one variant);
   `--no-skip` shows the current first error of the skipped ones. After a change of shared code also
   `-b slang,glsl,ispc,cuda -s all` (statuses of the last full run, see Progress).
3. Removal of setters (`setter_process.cpp`, `m_setters`, tests 004, 005): a separate task, when it is decided.
   Stage 12 (LiteNN with tensor cores) is for later, when the user decides; its variants are not agreed.
4. After the merge of `cuda` into `master` (decision of the user, 2026-12-22):
   - a test of composition (`composClasses`) with IPV kernels: all its tests 018, 019, 099, 100 use RTV kernels;
     composition must work on every back end;
5. App 05 has untracked `test_class_cuda_cuda.*` from a generation before the fix of the `_cuda` suffix: stale, not
   built, can be deleted.

## Triage after stage 2 (2026-12-22)

66 of 142 folders compiled completely (kslicer, nvcc of the `.cu`, g++ of the host `.cpp`), 33 stopped in kslicer.
The causes are in the table above.

## Previous state (triage of 2026-12-21)

The CUDA back end then: one template `templates_cuda/gen_class.cu` with the host class and the kernels in one `.cu`,
old `LiteMathCU.h` on CUDA built-in types. CUDA builds of tests already define `CUDA_MATH` for the host files too
(`add_kslicer_test` and the `CMakeLists.txt` of apps 04, 05, 08), so the layouts in the `.cu` and in the rest of the
program were the same; the problem of the old header is that user code (constructors, namespace `LiteMath`,
`float4x4`) does not compile with it. ktest knows the `cuda` back end
(`-DUSE_VULKAN=OFF -DUSE_CUDA=ON`, `--gpu`, outputs `zout_gpu*`). 5 folders have a `cuda` variant: 045, app 04, app 05,
app 08 pass; 044 fails to build (`CMAKE_CUDA_ARCHITECTURES all`). The host part of CUDA exists in 6 `main.cpp` and in
`add_kslicer_test` of `tests_common.cmake`.

All 142 folders checked with [python_scripts/cuda_triage.py](../python_scripts/cuda_triage.py) (kslicer `-shaderCC cuda`
with the first config, then `nvcc -c` of the generated `.cu`): 10 compile (026, 034, 041, 042, 044, 045, 052, 102, apps
04, 05); 19 fail in kslicer; 113 fail in nvcc. Causes, by the first error (after a temporary stub of namespace
`LiteMath`):

| # | Cause | Tests |
|---|-------|-------|
| M | old `LiteMathCU.h`: no namespace `LiteMath`, no `float4x4`, no constructors (`float2(x)`), missing functions — removed by stages 0 and 2 | apps 01-03, 07, 09-13, 15-18, 20, 21, 26, 27, 29, 30, 003, 006-015, 018, 019, 021, 022, 028, 031, 033, 035-038, 040, 043, 046, 050, 053, 054, 056, 061, 064-066, 069, 099, 106, 107, 109-111 |
| G | kslicer crashes in the template: graphics pipeline (`Kernel.threadName1`) | 080, 081, 083-087, 103, apps 31-36 |
| F | kslicer crashes in the template: `MainFunc.FullImpl.InputData` | 002, 005, apps 06, 19 |
| C1 | host class marks kernels `override`, but IPV kernels are not `virtual` (fixed for ISPC the same way) | 001, 016, 017, 027, 030, 047-049, 058, 060, 068, 074-078, 088-094, 096, 097 |
| C2 | RTV: `tid` declared twice | 051, 067 |
| C3 | setters / UBO: `type name is not allowed`, `... has no member "ubo"` | 004, 032, 057, 059 |
| C4 | locals of control functions are lost (`invGamma`, `scale`) | 062, 063 |
| C5 | scan, sort: `std::exclusive_scan` is left in host code | 023-025 |
| C6 | `push_back` from a kernel | app 08 |
| C7 | composition, virtual functions (`Evaluate`, `brightPixels_dev` undefined) | 100, app 28 (also 018, 019, 069, 099) |
| C8 | fp16 (`f32tof16`) | 070 (also 022, 053, 060) |
| C9 | constants and enums of the class (`INVALID_VALUE`) | 079 |
| C10 | methods of structs are not `__device__` (`Mat2::Mat2()`) | 108 (also 061, 107) |
| C11 | hash map (`device_vector` has no `find`) | 055, 056 |
| C12 | LiteNN (`neural.h` not found, no CUDA layers), block expansion with LiteNN | 071-073, 095, 104, 105, 112 |
| C13 | test-specific: `unmasked` (ISPC code), `too many initializer values`, `AllBufferReferences` | app 25, app 14, 020, 039 |

Many of C1-C13 may change with the new generator (stage 2): the host code is generated anew, kernels keep C++ code.
The triage is repeated after stage 2.

## Stages

### Stage 0. LiteMath

1. Branch `dev` of `msu-graphics-group/LiteMath`: the template and generator change of the prototype (`LiteMathCU.h`
   from the same template). Check: `LiteMath.h` byte-identical, unit tests with and without `CUDA_MATH`, nvcc on a test
   which calls every function on device (finds functions which cannot be `__host__ __device__`: `rand()`, `std::vector`,
   OpenMP; they stay host-only).
2. `Image2d.h/.cpp`: remove the `#ifndef CUDA_MATH` workarounds.
3. Generated files to `main`, update the submodule `apps/LiteMath`.
4. The old `LiteMathCU.h` is replaced. Its known users: the CUDA back end of kslicer itself (`cuda` variants of ktest
   045 and app 05 break until stage 2), HydraCore3 (`origin/cuda` "fix for HydraCore3").

### Stage 1. Infrastructure

Done (see Progress).

1. `tests_common.cmake`: `CUDA_MATH` for all files of a CUDA build, `CMAKE_CUDA_ARCHITECTURES native` before
   `enable_language(CUDA)` if not set, `--expt-relaxed-constexpr` (`std::min/max` in device code). Sources of the new
   generated files in `add_kslicer_test` are added in stage 2.
2. kslicer: a clear error for features the CUDA back end does not have (graphics pipeline until stage 10, textures until
   stage 6, ray tracing until stage 8) instead of a crash in the template (G) or a failure of nvcc; `requireFeatures` reports
   them from `features.md`, where they are ❌ for CUDA.

### Stage 2. New generated code

Done (see Progress).

`templates_cuda/` and `tr_host_cuda.cpp`/`shaders_cuda.cpp` produce the files of the target design:

1. `kslicer_cuda_rt.h/.cu` (copied), `<name>_generated_kernels.h`, `<name>_generated.cu`, `<name>_generated.h/.cpp`;
2. kernels keep the C++ code of the input (LiteMath constructors, methods, functions); the CUDA rewriter only replaces
   thread loops, members (buffers, UBO) and service calls; replacement of constructors by `make_*` and other
   workarounds for the old `LiteMathCU.h` are removed;
3. copies of used structs in the kernels header with `static_assert` of their layout in the host code;
4. control functions: version for CPU pointers and `<Func>Cmd(stream, ...)`; plain members through pinned staging;
   timestamps with events;
5. check on the 10 tests which compile now and on the 4 ktest variants (their own `CMakeLists.txt` and `main.cpp`
   updated); then repeat the triage.

### Stage 3. Host part of tests (mechanical)

Done (see Progress).

For every test: `#if defined(USE_CUDA)` in `main.cpp` (`Create<Class>_Generated()`, output `zout_gpu*`), CUDA in
custom `CMakeLists.txt` (most tests use `add_kslicer_test`), a `cuda` variant in `ktest.json`; a variant whose cause is
not fixed yet gets `"skip"`. Failures of comparison become items of stage 4.

### Stage 4. Translator fixes

In the order of the table, each fix enables CUDA variants of its tests and updates `features.md`:

(C1, C3, C6, C9, C10 of the first triage are done by stages 2 and 3.)

- C4, C13, C16, C17 — done (2026-12-22); C2 turned out to be the absence of RTV for CUDA: stage 9;
- C5: scan and sort with CUB (`cub::DeviceScan`, `cub::DeviceMergeSort`) — done (2026-12-22);
- reductions C15 (vector types, member arrays, warp reductions for all types) — done (2026-12-22);
- block expansion C14 (030, 092-097): `__shared__`, `__syncthreads()`, block size of the launch — done (2026-12-22);
- H: CUDA versions of the hand-written host code of 002, 064, apps 06, 19 — done (2026-12-22);
- composition, inheritance, virtual functions (C7), hash map (C11), fp16 (C8), LiteNN (C12, without cooperative
  vectors) — done (2026-12-22).

### Stage 4b. Simple synchronous CUDA code (default)

Done (2026-12-22, see Progress), except the checks on CUDA 11 and with HIP.

Request of the user (2026-12-22): a separate set of templates which generates the simplest possible CUDA code, an option
**on by default**. It must not need a recent CUDA: no streams, graphs, events, stream-ordered allocation; a synchronous
version of the class. In particular it must work with old versions of CUDA and with CUDA clones such as HIP. The code of
stages 2-3 (streams, `<Func>Cmd(stream, ...)`, graph capture) becomes the non-default variant, stage 11 develops it.

Design (agreed with the user on 2026-12-22):

- an option of kslicer, for example `-cuda_async 0|1` (default 0: simple code), and the templates of the simple code
  in their own folder (`templates_cuda/simple/`); kernels (`.cu`) and the kernels header are the same for both variants
  where possible, the difference is the host class and the runtime;
- runtime of the simple variant: `cudaMalloc`/`cudaFree`, synchronous `cudaMemcpy`/`cudaMemset`, launches in the default
  stream, `cudaDeviceSynchronize`; no pinned staging (plain members are copied by `cudaMemcpy`), no events (times by
  `std::chrono` with synchronization), local vectors by `cudaMalloc`/`cudaFree`;
- the control function for CPU pointers and the one for device pointers (without a stream argument; the name, `<Func>Cmd(...)`
  or `<Func>GPU(...)`, is chosen during the work), no graph support;
- indirect dispatch through dynamic parallelism, as in the asynchronous variant (`<Kernel>_Indirect<<<1, 1>>>` reads the
  size on the device and launches the kernel; relocatable device code). Decision of the user: neither reading the size to
  the host nor a grid-stride loop; so on HIP, which has no dynamic parallelism, indirect kernels are not supported;
- the same split of host `.cpp` and device `.cu` (needed for `CUDA_MATH` and does not depend on the CUDA version); the
  lowest supported version is CUDA 11 (C++17 in device code);
- `hip`: the same templates with `{{cuda}}` = `hip` (the runtime has `{{cuda}}` prefixes already), build through hipcc;
  checked without hardware by `hipcc` compiling for a CPU target or only by compilation;
- ktest: the `cuda` variants test the default (simple) code, `cuda_async` variants (`"options": {"-cuda_async": 1}`)
  the other one on a subset of tests.

Order: after stage 4 (its fixes are mostly in the kernel code shared by both variants), before stages 6-11, so that
textures, OptiX, megakernel and the graphics pipeline are implemented with both variants in mind.

### Stage 5. Vulkan shaders for any host layout

The layout of structs is a property of the build (`CUDA_MATH` or not), and the Vulkan back end must follow it: kslicer
parses user code with the defines of `kmake.json`, so with `CUDA_MATH` clang sees the CUDA layout. Now buffers of a
struct are declared with std430 or scalar layout, whichever is the same as the host layout (`NeedScalarLayout`); the UBO
is made by kslicer with dummy padding fields. With CUDA alignment many structs match neither layout, for example
`{float; float4; float2; float3}`: host 0/16/32/40 (size 64), std430 0/16/32/48, scalar 0/4/20/28 (size 32).

1. Done. Copies of user structs in shaders (Slang and GLSL) with scalar layout and explicit padding fields where the host
   layout needs them (any host layout with 4-byte aligned offsets); also useful without CUDA. A test with such structs
   with and without `CUDA_MATH`: 114.
   - `GetStructPadding` (`hashmap.cpp`): a struct gets `uint kslicerPadN[k];` fields when its scalar layout (with padded
     nested structs) is not the C++ one; without `CUDA_MATH` all LiteMath types are 4-byte aligned and nothing changes.
     `NeedScalarLayout` declares buffers and UBO members with such structs with scalar layout; the GLSL UBO got scalar
     layout too (test 111 had a skip for GLSL because of it).
   - Aggregate initialization in shader code (`S s = {a, b};`, GLSL `S s = {};`) gets zeros for padding fields; designated
     initializers and brace elision are left as they are.
   - ktest: `"cmake": [...]` of a variant (own build folder), used for `-DUSE_CUDA_MATH=ON` of 114.
2. Done. `static_assert` of `sizeof`/`offsetof` of every struct used in shaders in the generated Vulkan host code
   (`InitVulkanObjects`): if a class generated without `CUDA_MATH` is built with it (or the other way), the build fails
   with a message instead of wrong results (checked by hand on 114). The Vulkan host header lost its old `CUDA_MATH`
   branch with global `int2`, ... (LiteMathCU.h has the names in namespace `LiteMath`).
3. Optional, by demand: shaders for both layouts in one generation (two sets of SPIR-V, chosen by `CUDA_MATH`).
4. Done (moved here from "after the merge" by the user, 2026-12-22): `LiteRS::Pipeline::polygonMode` in the Vulkan
   graphics pipeline. The pipeline state and its recreation in `ResizeGraphicsTargets()` after a change of the mode came
   from master (38177d11, another author); `fillModeNonSolid` and the point size 1 in vertex shaders (Slang
   `SV_PointSize`, GLSL `gl_PointSize`) were added here; test 113.

### Stage 6. Textures and images

`Texture2D`/`Image2D`/combined image samplers: texture objects (`cudaTextureObject_t`, hardware filtering and
addressing) and surface objects for writes, or buffers with software sampling as in ISPC; arrays of textures. Tests 006,
007, 008, 066, apps 14, 15, 20.

Decision of the user (2026-12-22): hardware texture and surface objects, not software sampling as in ISPC. Images live
in `cudaArray`s; `sample()` is `tex2D` of a texture object (filter, address mode and sRGB of the sampler), `img[int2]`
reads and writes go through a surface object. Results of filtering are those of the hardware (as in Vulkan), not of
the CPU; images with `TILED4x4` layout are converted on the host when copied.

Done (see Progress). Not done: `img[c].x` (a member of a texel of a non-const image: the proxy of the texel has no
fields), `ITexture2D`, `-halfTex`; `<Func>Cmd` of `-cuda_async 1` takes images of members and images which `<Func>`
copied (a public registration of images is possible if needed). App 20 waits for stage 8.

Order changed by the user on 2026-12-22: ray tracing (now stage 8) before RTV (now stage 9), since several tests and
samples trace rays in one ordinary kernel; the graphics pipeline is planned as stage 10; CUDA Graphs (was stage 7) moved
to the end as stage 11 and may be not done. There is no stage 7 now.

### Stage 8. Ray tracing through OptiX

`ISceneObject` (CrossRT) for CUDA: software BVH first (`rt_bvh_sw`, the C++ BVH traversal through composition, a
reference), then OptiX 7+ (`libnvoptix.so` is in the driver; the headers of the OptiX SDK are not on this machine: `pbrt-v4/src/pbrt/gpu/optix/optix.h` is a file of pbrt, not of the SDK; the headers are needed, e.g. from the OptiX SDK or the public repository NVIDIA/optix-dev): GAS/IAS from
`AddGeom_Triangles3f`/`AddInstance`, `RayQuery_NearestHit`/`AnyHit` in kernels become `optixTrace` from raygen programs
launched with `optixLaunch`, custom primitives as intersection programs, instances, scene append. OptiX programs are
device code too, so they fit the split of host and device files. Tests 019, 035-038, 046, 065, apps 01, 16-18, 20,
HydraCore3.

First the tests and samples which trace rays in ordinary (IPV) kernels and do not need RTV: 046, 065, app 18, the ray
tracing part of app 36 (its graphics pipeline is stage 10). The others use RTV kernels and are finished after stage 9:
019, 035-038, apps 07, 16, 17, 20 (app 20 also needs textures of stage 6).

Done (see Progress): software ray tracing and OptiX for IPV kernels with triangle meshes. Not done: custom primitives
(intersection programs; `-shaderCC cuda` rejects a not composed acceleration structure with an intersection shader),
motion blur (`AddInstanceMotion` takes the first matrix), OptiX kernels with block expansion, reductions or indirect
dispatch (an error of kslicer), HIP (OptiX is CUDA only). OptiX 9.1 needs a newer driver than 580 (ABI version), 9.0 works.

### Stage 9. RTV megakernel and wavefront

Composition (`composClasses`) is an important feature which must work on every back end (the user, 2026-12-22): its
CUDA mark is 🟡 only because all its tests (018, 019, 099, 100) use RTV kernels, so RTV is needed for it as well; a test
of composition with IPV kernels would check it on CUDA before this stage. Virtual functions stay experimental.

Now one launch per kernel, control function on the host. Megakernel: all kernels of a control function joined into one
`__global__` (`-megakernel 1`, as on Vulkan and ISPC); wavefront: separate kernels with payload buffers, persistent
threads as an option. Tests 051, 067, apps 02, 03, 07, 16, 17, 20; `"megakernel": true` in `ktest.json`. Then the new
HydraCore3 on CUDA in both modes, compared with Vulkan.

The ordinary RTV mode (`-megakernel 0`, one launch per kernel) does not exist for CUDA either (C2, found in stage 4): the
kernels of `gen_class.cu` declare the thread index once more, locals of the control function are passed to kernels as
`&temp` instead of per-thread buffers, the thread counts (`iNumElementsX`) are not defined. It is the wavefront mode
of this stage and is done first (051, 057, 067, apps 01-03, 21).

Done (2026-12-24, see Progress): wavefront and megakernel; the `cuda` variants of RTV tests have `"megakernel": true`
(both modes). Composition works on CUDA now (018, 019, 099, 100). Not done: persistent threads (`-persistent 1`).

### Stage 10. Graphics pipeline on a software rasterizer on GPU

Request of the user (2026-12-22): the graphics pipeline (`LiteRS`, `apps/LiteMath/raster.h`) is needed on CUDA too,
based on a software rasterizer on GPU, as ISPC does it on CPU. Detailed plan (2026-12-24, a proposal to agree with the
user, agreed 2026-12-24; the user's decisions are marked **[agreed]**).

#### 10.0 Requirements

- The same semantics as the C++ `LiteRS` (the reference of every back end): 8 bits of sub-pixel precision, int64 edge
  functions, top-left rule, clipping by near/far/guard band (Sutherland-Hodgman), culling by `VkFrontFace`, early depth
  test (`depthTest`, `depthWrite`, `depthCompare`), blending NONE/ALPHA/ADD in the order of primitives, up to 4 color
  targets RGBA32F / RGBA8 / RGBA32_UINT and a D32 depth target, perspective correct varyings and flat data of the first
  vertex, polygon modes FILL/LINE/POINT (DDA lines of `RasterizeLines`), scissor of the viewport.
- Coverage must match C++ bit for bit (the same fixed point integer math); colors and depth within float rounding (as
  ISPC: tests compare images with C++).
- All features of `features.md` `gp_*`: draws with/without PS, indexed (index buffer from an offset), instanced,
  indirect counts from class data, several pipelines, `Clear`, textures in PS (apps 31, 32: a render target is sampled
  later), not interpolated data, polygon modes.
- Tests: 080, 081, 083-087, 103, 113 and apps 31-36 (34 is the raster benchmark, 36 also traces rays).

#### 10.1 Existing approaches (survey)

| Approach | Order of primitives (blending, equal depth) | Large triangles | Small triangles | Complexity |
|---|---|---|---|---|
| Laine, Karras 2011, "High-Performance Software Rasterization on GPUs" (cudaraster, BSD): sort-middle, setup -> bin raster -> coarse raster -> fine raster, tiles 8x8, a warp per tile | yes | good | good | high (4-5k lines, persistent warps, tuned for Fermi) |
| Kenzel et al. 2018, "A High-Performance Software Graphics Pipeline Architecture for the GPU" (cuRE): streaming, persistent megakernel, queues | yes | good | good | very high |
| FreePipe (Liu et al. 2010), Nanite-like software raster: a thread per triangle, 64-bit `atomicMin` of depth and payload | no (only depth / visibility buffer) | bad | very good | low |
| Naive tile loop: a block per tile tests all triangles | yes | good | bad (O(tiles x triangles)) | very low |

Proposal: the architecture of Laine and Karras in a simplified form (one level of binning, no persistent threads in
the first version) with the math of `raster.h` (so that results match the C++ reference; cudaraster has its own fixed
point and setup and would not match). The C++ `LiteRS` and ISPC are sort-middle too (bins 64x64), so all back ends keep
one model. A fast path for small triangles (FreePipe style) is an optional later optimization for depth-only draws.

#### 10.2 Pipeline of one draw (device)

1. **Vertex + setup kernel**, a thread per input triangle (instance x triangle): fetch indices, call the VS 3 times
   (vertex pulling, `Vertex<V>` with flat data), trivial reject, clipping, culling, `SetupTriangle`; the first result
   triangle goes to slot `triId`, triangles produced by clipping (rare) to a spill buffer with a key (triId, sub).
   **[agreed]** VS per corner first (simple; the VS runs up to 6 times per shared vertex of an indexed mesh); a separate
   VS pass over the vertex range [min, max] (as C++) can come later.
2. **Binning**: a kernel counts tiles (16x16 pixels) covered by the bbox of each triangle, exclusive scan (CUB), a
   kernel writes (tile, key) pairs, stable radix sort by tile (CUB `DeviceRadixSort`, key = tile and primitive order),
   tile ranges by `RunLengthEncode` or a search. The order of triangles in a tile is the order of primitives.
3. **Fine raster kernel**: a block per non-empty tile, a thread per pixel (16x16 = 256 threads); triangles of the tile
   are loaded to shared memory in batches, each thread tests its pixel (edge functions of `EdgesAt`, bias of the top-left
   rule; LINE/POINT: the pixel is on the DDA line / is the vertex pixel, the same double math as `RasterizeLines`), depth
   test, interpolation, PS (an inline `__device__` call), blending, writes of targets. A pixel is owned by one thread,
   so no atomics, and the result does not depend on scheduling.
4. **Batches**: large draws (millions of triangles, instancing) are split into batches of bounded memory processed one
   after another (the order of primitives is kept).

Render targets and depth are the `image_storage` of stage 6 (cudaArray + surface object): the raster kernel reads and
writes them through surfaces, later kernels and samplers of PS see the same images, host layouts (TILED4x4, BINS) are
converted on copies as now. `Clear` is a fill kernel.

#### 10.3 Code structure

- `templates_cuda/kslicer_cuda_raster.h` (new, copied to the generated folder like `kslicer_cuda_rt.h`): device port of
  the core of `raster.h` (`Triangle<V>`, `ClipTriangle`, `SetupTriangle`, `EdgesAt`, `Interpolate`, `Blend`, packing,
  lines, points) and the kernels above as templates over a `Draw` struct of the generated code
  (`struct Draw { __device__ float4 VS(uint vert, uint inst, V* out, F* flat); __device__ PSOut PS(const V&, const F&); }`),
  the same way the CUB scan/sort are used. **[agreed]** a port, not CUDA annotations in `raster.h` (the CPU reference
  stays CUDA independent); a test checks that the port matches it.
- Translator: VS/PS kernels are allowed for CUDA (the check of `kslicer_main.cpp` for "graphics pipeline" is removed);
  shaders become `__device__` functions of the device class (as member functions of kernels); `tr_host_cuda.cpp` rewrites
  `LiteRS::Clear/Draw*` of control functions into calls of generated host functions (the Vulkan rewriting of
  `tr_host_vulkan.cpp` and the JSON `GPDraws` of `graphics_pipeline.cpp` are reused); pipeline state (viewport, cull mode,
  polygon mode, depth and blend settings) is read from the host `LiteRS::Pipeline` member at each draw and passed to
  kernels, so changes between draws need no recreation.
- Indirect counts (`gp_indirect`): first agreed as not supported in the first version. **[agreed, changed 2026-12-24]**
  so that CUDA behaves as Vulkan: counts which read data of the class are computed on the device by a small kernel
  (`kslicer_DrawCounts`, the expressions of the Vulkan indirect draws) and read back to the host (`ReadDrawCounts`, the
  host waits, as for the sizes of the buffers of a draw); how to avoid this read is decided with a real indirect draw
  (device-side launch, stage 11).
- Templates: draw structs in `gen_class.cu`, their launch functions in `gen_kernels.h`, host functions of draws in
  `gen_host.h` of both host variants (simple and `-cuda_async 1`).

#### 10.4 Steps

1. Prototype without the translator: the device rasterizer and a test that draws random triangles (all polygon
   modes, culling, clipping, blending, depth modes, tile borders, sub-pixel edges) with C++ `LiteRS` and on GPU and
   compares coverage bit for bit, colors within rounding (like `apps/LiteMathAux/raster_test`).
2. Translator and templates; test 080, then 081, 113, 103.
3. Instancing and batches: 083, 084; 087 (counts from local variables are ordinary draws).
4. Apps 31 (texture in PS), 32 (shadow map 2048^2, depth only, sampled depth), 33 (3 targets), 35, 34 (benchmark: time
   of SMALL / MEDIUM / LARGE against Vulkan and C++), 36 (with ray tracing).
5. `ktest.json` cuda variants, `features.md` CUDA marks of the `gp_*` rows, `compute-sanitizer` (memcheck, racecheck)
   on 080, 103, app 32, ordering check on large inputs (blending of many overlapping triangles, many runs).
6. Optimizations only if needed: hierarchical tile tests (skip of empty 8x8 / 4x4 sub-blocks), a separate VS pass,
   small triangle path, Hi-Z per tile.

### Stage 11. CUDA Graphs and asynchronous execution (may be not done)

`<Func>Cmd` with stream capture works from stage 2. This stage makes it convenient and fully asynchronous: helpers to
capture a control function into a graph (or a kslicer option), several pinned staging buffers for plain members (now
`UpdatePlainMembers` waits for the stream before writing the staging), update of graph parameters
(`cudaGraphExecUpdate`), several streams; a test which compares graph and direct execution and measures them.

### Stage 12. LiteNN with tensor cores (later; added 2026-12-24 by the user, not started)

Now (C12) kernels call `neural.h` as ordinary loops (fp32 accumulation, fp16 rounding as on the CPU): results are
right, but tensor cores are not used (`nn_coop_vec` 🟡, `bev_nn_block` 🧪 in `features.md`). Variants to choose from
when the stage starts (not agreed yet):
1. `LinearForwardBlock` of block expansion kernels (095) on tensor cores through WMMA / `mma.sync` (fp16 inputs, fp32
   accumulation), the analog of `-coop_matrix 1` of Slang: the batch of vectors is already in shared memory.
2. `LinearForward*` and `MLPForward4LeakyReLU` of ordinary kernels (a vector per thread: 071-073, 104, 105, 112, the
   analog of cooperative vectors of Slang): vectors of the threads of a warp are gathered into a matrix and multiplied
   by `mma.sync`; threads of a warp which do not call the layer (divergence) need a fallback to the loop.
3. Cooperative vectors of OptiX (`optixCoopVec*`): only in OptiX programs (`<name>_optix.cu`), so only for kernels
   which trace rays; the weights need the layout of OptiX.
Checks: the same results as the CPU within fp16 rounding (the tests above), time against the loops and against Slang
with cooperative vectors on the same GPU.

### Not planned

HIP/MUSA on hardware (no hardware here; the generator should keep `hip` working where it is cheap: the runtime wrapper
maps to `hip*` calls).

## Progress

- 2026-12-21: triage; prototype of the target design (`other/cuda_proto/`, local).
- 2026-12-21: stage 0 done. LiteMath `dev`: 3050edd (`ushort2` is 4 bytes), 228827e (`LiteMathCU.h` from the template;
  the unit tests of LiteMath called from a CUDA kernel give the same results as on the host, 183 of 183), 27b4e54
  (`Image2d`); `main`: 05bef13, 95aa442, 578a478 (the same, generated files). Submodule `apps/LiteMath` updated:
  ktest with Slang, GLSL, ISPC (547 runs, tests and apps) gives the same statuses as before. The `cuda` variants of
  ktest: apps 04, 08 pass, 045 and app 05 fail to build until stage 2 (the old CUDA back end needs the old
  `LiteMathCU.h`: `clamp` and `ReduceAddInit` in the global namespace), 044 failed before (`CMAKE_CUDA_ARCHITECTURES`).
- 2026-12-21: stage 1 done.
  - kslicer stops with `error, graphics pipeline (kernel 'kernelVS_Color') is not supported by CUDA back end yet`
    (also textures as members or kernel arguments, ray tracing): 32 folders of the triage (G: 080, 081, 083-087, 103,
    apps 31-36; textures: 006-008, 066, apps 14, 15; ray tracing: 019, 035-038, 046, 065, apps 07, 16-18, 20).
    Still crash in kslicer: F (002, 005, apps 06, 19); 095 stops with the block expansion error of LiteNN.
  - `tests_common.cmake`: `native` architectures, `CUDA_MATH`/`USE_CUDA` for all files, `--expt-relaxed-constexpr`.
  - Found on the way: `InterlockedAdd` of the new `LiteMathCU.h` was not atomic in device code (the host body) —
    LiteMath `dev` c1b3e2a, `main` 7ae5344: `atomicAdd` in device code, `atomicCAS` loop for `double` before sm_60
    (checked on 2^20 threads for sm_89 and for PTX of sm_52). The old CUDA back end needs `InterlockedAdd` in the
    global namespace, so 041 and 042 stop compiling until stage 2.
  - 045: `#ifndef CUDA_MATH` workaround in `test_class.cpp` removed.
  - ktest `cuda`: 044, 045, apps 04, 08 pass; app 05 fails to build until stage 2 (`clamp` in the global namespace
    of the old `.cu`).
- 2026-12-22: stage 2 done. New templates `templates_cuda/kslicer_cuda_rt.h/.cu`, `gen_kernels.h`, `gen_class.cu`
  (kernels only), `gen_host.h/.cpp`; `tr_host_cuda.cpp` renders them.
  - kslicer parses with `CUDA_MATH` for the CUDA back end (clang sees `LiteMathCU.h`: the host layout and the names);
    `include/` is processed as for Slang (declarations are copied to the kernels header).
  - Kernels header: early config and user macros before `LiteMath.h` (`HALFFLOAT`), using-declarations of the names of
    namespace `LiteMath` taken from the AST (without names declared by the user or defined as macros), used structs
    with `KSLICER_DEV` before methods and free functions in source order, UBO with `device_vector` of vector members.
  - Host: control functions for CPU pointers (allocation, copies, `<Func>Cmd`, events), `<Func>Cmd(stream, ...)`,
    `<Func>Body`, kernel methods as launches (no `override`: C1), `memcpy` and `ReduceAdd*` of control functions
    rewritten to stream calls; `static_assert` of `sizeof`/`alignof`/`offsetof` of shared structs.
  - Tests: `add_kslicer_test` and the `CMakeLists.txt` of 045, apps 04, 05, 08 build the new files; `BasicLogic.h` of
    apps 05, 28: `_HostDevice_` by `__CUDACC__`/`__HIPCC__`.
  - ktest `cuda`: 044, 045, apps 04, 05, 08 pass, `compute-sanitizer`: 0 errors. Triage: 66 of 142 compile (see
    Current state).
- 2026-12-22: stage 3 done.
  - `apps/kslicer_cuda.cmake`: `kslicer_add_cuda(<target> <name>_cuda)` builds the kernels and the runtime with nvcc
    (relocatable device code: indirect dispatch launches kernels from kernels), adds the host class to the target,
    `CUDA_MATH`/`USE_CUDA` for the folder; `tests_common.cmake` uses it.
  - `main.cpp` and `CMakeLists.txt` of all tests and samples (except setters, graphics pipeline and H): `USE_CUDA`, and
    `USE_VULKAN` where the old ones were Vulkan only (Vulkan sources under `if(USE_VULKAN)`); a `cuda` variant in every
    `ktest.json`, `"skip"` with the cause for the 69 which do not work.
  - Fixes: local `std::vector` of a control function passed to kernels becomes `kslicer_cuda::local_vector` (device
    memory allocated and freed in the stream, works with graph capture; 048, 049); thread index cast by `static_cast`
    (032).
  - ktest: a `cuda` executable without the CUDA runtime of kslicer fails the build stage (`CMakeLists.txt` with two
    `add_executable`, the CUDA block in the Vulkan branch: `--gpu` ran the CPU class and the comparison passed).
  - ktest with Slang, GLSL, ISPC: the same statuses as before (547 runs). `features.md`: CUDA column filled.
- 2026-12-22: stage 4b done.
  - `-cuda_async 0|1` (default 0). The simple variant: host class `templates_cuda/simple/gen_host.h/.cpp`, the default
    stream, `cudaMemcpy`/`cudaMemset`/`cudaDeviceSynchronize`, plain members in ordinary host memory, times by
    `std::chrono`, `local_vector` by `cudaMalloc`/`cudaFree`, CUB temporary memory by `cudaMalloc`; the control function
    for device pointers is `<Func>GPU(...)`: it copies plain members to the device, runs the body, copies them back
    (waits) and calls `ReadPlainMembers()`. Indirect dispatch: dynamic parallelism, as in the asynchronous variant.
  - `kslicer_cuda_rt.h/.cu`, the kernels header and the `.cu` are shared: `{% if CudaAsync %}` only for the stream
    arguments; `KSLICER_CUDA_ASYNC` in `kslicer_cuda_rt.h` for hand-written code (002, apps 06, 19 support both).
  - ktest: `cuda` variants test the simple code, `cuda_async` variants (`"options": {"-cuda_async": 1}`) 23 tests and
    samples: 002, 003, 023-026, 045, 048, 055, 056, 059, 064, 068, 069, 071, 092, 095, 109, apps 04, 06, 08, 19, 27.
    118 OK, 31 SKIP; `compute-sanitizer` memcheck of the simple variant: 0 errors on 003, 023, 025, 055, 059, 064, 069, 092, 102.
  - Not checked: CUDA 11 (only CUDA 12.9 is installed; `std::sort` uses `cub::DeviceMergeSort`, which older CUB may
    not have) and HIP (no hipcc).
- 2026-12-22: stage 5, item 4 (polygon modes of the Vulkan graphics pipeline): master merged into `cuda` (38177d11:
  `polygonMode` from the pipeline state, pipelines recreated by `ResizeGraphicsTargets()`), plus `fillModeNonSolid` and
  the point size; test 113 (lines with back face culling and points into two targets, then a change of the mode to fill
  and back): Slang, GLSL (all `_dr`/`_ol`/mega variants) and ISPC pass, 0 messages of the validation layers. Vulkan lines
  are not the DDA of LiteRS (285 against 250 pixels of one triangle): the test compares them within one pixel.
- 2026-12-22: stage 5 items 1 and 2 done: padding fields of struct copies for the host layout, scalar layout of buffers and
  the UBO (also GLSL), zeros for padding in aggregate initialization, `static_assert` of the layout in the Vulkan host code;
  test 114 (slang, glsl, both with `CUDA_MATH`, cuda; ispc skipped: pointer arguments of structs with `float2`/`float3`),
  111 glsl works now.
- 2026-12-23: stage 6 done: hardware textures.
  - `kslicer_cuda_rt.h/.cu`: `device_image2d<T,NS>` (surface object, `NS` texture objects, one for each `Sampler`
    member; `img[int2]` returns `T` for const images and a proxy with `=`, `+=`, ... for others; texels out of the image
    read as zero, writes to them skipped), `device_texture` (`ICombinedImageSampler`, `p->sample(uv)` through
    `operator->`), `image_storage` on the host: CUDA array, surface and texture objects from the VkFormat of the image
    (normalized reads of 8 and 16 bit formats, sRGB, address modes, filter, border color); copies by
    `cudaMemcpy2D(To|From)Array`, in the stream with `-cuda_async 1`.
  - Kernels header: `template<typename T> using Image2D = device_image2d<T, NS>` in the namespace of kernels, image
    fields of the UBO; `img.sample(m_sampler, uv)` gets the index of `m_sampler` (`CudaRewriter::RewriteSamplerArgument`).
  - Host: copies of `Image2D` members (re-created when the size or the format change), `ICombinedImageSampler` members
    and vectors of them in `CommitDeviceData()`; images of arguments of control functions are copied for the time of the
    call (`<Func>GPU`; `<Func>` with `-cuda_async 1`), non-const ones are read back; the host class finds the copy of
    an image by its address (`ImageOnDevice`), so kernel calls of control functions get the handle.
  - Vulkan, found by the new test 115: an output (non-const) `Image2D` argument of a control function was created with
    buffer usage flags (no `STORAGE`, kernels did not write it) and its `ReadImage` call did not compile; fixed in
    `templates/vk_class.cpp`.
  - Tests: 006-008, 066, apps 14, 15 work (`cuda_async` variants of 007, 066, app 14), new test 115 (`float` image
    written by a kernel and sampled, RGBA8 texture with two samplers, input and output images of the control function;
    all back ends but ISPC). Slang, GLSL, ISPC: the same statuses as before (719 runs with CUDA).
- 2026-12-23: stage 8, software ray tracing done (composition, `"composClasses"`).
  - kslicer: a composed `ISceneObject` member is no longer rejected on CUDA (only hardware ray tracing is: a member which
    is not composed or has an intersection shader); member functions of the composed class keep `p->x` for pointer
    arguments on CUDA (`NeedToRewriteMemberExpr` turned it into `p.x`, as for GLSL/Slang where they are `inout`);
    `typedef struct X Y;` of the kernels header is written as `struct X; typedef struct X Y;`, otherwise the host
    compiler, which sees the user headers too, takes the host `::X` (app 18, `RandomGen`).
  - Templates: parameters of `Launch_` functions are `kslicerSizeX/Y/Z` (`a_sizeX` of 046 collided with them);
    `InitCUDA()` replaces an implementation of the composed member of another type (Embree of app 18) by the composed
    class, as the Vulkan code replaces it by `VulkanRTX`; the host header includes the header of the composed class if
    the main header does not (`PrefixDataInclude`).
  - Tests: 046 (`BFRayTrace` with an intersection function), 065 (`CommitAppendedData`, re-allocations of BVH data),
    app 18 (new `kmake_sw.json` with `BVH2CommonRT`, the `cuda` variant uses it); CMakeLists of them include
    `kslicer_cuda.cmake` before `add_subdirectory(RayTracing)` (CrossRT gets `CUDA_MATH`). `compute-sanitizer`: 0 errors.
- 2026-12-24: master merged into `cuda` (tests 21-112 use `add_kslicer_test` of `apps/tests/tests_common.cmake` and
  `-new_rawname 1`: generated files are `<MainClass>_generated*`, CUDA ones `<MainClass>_generated_cuda*`). The CUDA
  part of `tests_common.cmake` is `kslicer_cuda.cmake` (`CUDA_MATH` for all files, `kslicer_add_cuda`) plus
  `LiteMathAux` for `neural.h`; 046 and 065 keep their own CMakeLists (CrossRT must be compiled with `CUDA_MATH`, the
  prebuilt `tests_common` library is not). `kslicer_cuda.cmake`: without a GPU (CI) `CMAKE_CUDA_ARCHITECTURES` is
  `75-virtual` instead of `native`. The ISPC skips of 080, 081, 083, 084, 087, 103 (layout of `Triangle`) are removed:
  dae2cd22 fixed it in `cuda`. Test 045 did not compile on master with the old CUDA back end; in `cuda` it passes. 719
  runs: the same statuses as `ktest_logs/20261223_001838` (stale build folders of the tests with new CMakeLists had to be
  deleted: `CrossRT_LIB_DEPENDS` of the old CMakeCache).
- 2026-12-24: stage 8, OptiX (hardware ray tracing) for IPV kernels.
  - kslicer: `RayQuery_NearestHit/AnyHit(Motion)` of a not composed acceleration structure member become
    `kslicer_cuda::RayQuery_*(kslicerAccel_<member>, ...)` (`CudaRewriter`); kernels which use such members (`RTXNames`)
    are OptiX raygen programs `__raygen__<kernel>` of the new `<base>_optix.cu` (`templates_cuda/gen_optix.cu`), the
    other kernels stay in `<base>.cu`; kslicer removes `<base>_optix.cu` of an earlier run if there are no such kernels.
    Only custom primitives (an intersection shader) of such a member are rejected now.
  - Device code: launch parameters `kslicerOptixParams` (the UBO pointer, traversable handles, arguments of each OptiX
    kernel); `ubo` and `kslicerAccel_<member>` are macros of them in the OptiX module; `RayQuery_*` are `optixTrace` with
    6 payload values there (t, primId, instance index, `instanceId` = geomId, barycentrics) and `__trap()` in ordinary
    kernels. One hit group (closest hit), miss programs for nearest and any hit (`TERMINATE_ON_FIRST_HIT`). The atomics
    of the kernels are shared by both files (`templates_cuda/inc_atomics.cu`).
  - Host: the pipeline (module, program groups, SBT with one raygen record per kernel) is created by
    `CreateOptix(context, m_uboDev)` in `InitCUDA()`, which also wraps the scene of the user in `RTX_Proxy` with
    `OptixRT` (as `VulkanRTX` for Vulkan); `UpdateOptixScenes()` before each OptiX kernel takes the handles after
    `CommitScene()`. Both template sets (simple and `-cuda_async 1`).
  - CrossRT (submodule RayTracing): `OptixRT` (library `CrossRT_optix` with `USE_OPTIX`, built only if linked: classes
    without OptiX kernels do not depend on OptiX; GAS per geometry, IAS in `CommitScene`), driver API only:
    `cuda_runtime.h` brings CUDA vector types which collide with `using LiteMath::float4` of `CrossRT.h`.
  - CMake (`apps/kslicer_cuda.cmake`): finds the OptiX headers (`OptiX_INSTALL_DIR`, `/opt/optix`) and sets `USE_OPTIX`
    for CrossRT; `kslicer_add_cuda` compiles `<name>_optix.cu` to OptiX IR (`CUDA_OPTIX_COMPILATION`, CMake 3.27) and
    embeds it (`apps/kslicer_embed.cmake`: bin2c of CUDA writes C with internal linkage); configuring depends on
    `<name>_kernels.h`, so a new run of kslicer with or without OptiX kernels is picked up.
  - Tests: app 18 `cuda_hw`, `cuda_hw_async` (`kmake.json`: 109 pixels of 1M differ from Embree by at most 3),
    065 `cuda_hw` (`kmake_hw.json`); `compute-sanitizer`: 0 errors. Skip reasons of 019, 035-038, apps 07, 16, 17, 20
    are updated (RTV, C7).
  722 runs of `-b slang,glsl,ispc,cuda -s all` (`ktest_logs/20261224_122727`): the same statuses as before, plus the 3
  new OptiX variants (OK).
- 2026-12-24: stage 9, the wavefront part (RTV kernels with `-megakernel 0`).
  - `<Func>Block(..., a_numPasses)` of the generated class runs the rewritten control function on the host (`<Func>Body`)
    once for all threads: `kgen_threadsNum` is the product of the thread counts (`tid`, `tidX*tidY`), locals of the control
    function passed to kernels by pointer (payload) are `kslicer_cuda::local_vector` of all threads (their declarations
    become comments), `&x` is `x.data()`; the flags of the threads (`kgen_threadFlags`, the `KGEN_FLAG_*` of Vulkan) are
    zero at the start. `if(!kernel(...)) break;` becomes the kernel call, `if(payload condition) break;` is removed (the
    kernels check the condition for each thread, as on Vulkan).
  - Kernels (`gen_class.cu`, `gen_optix.cu`): the thread index arguments are computed from the launch, the bounds
    `iNumElementsX/Y/Z` and the mask of flags `tFlagsMask` (`outOfForFlags`, `inForFlags`, the N/D variants, chosen as
    on Vulkan and ISPC) are arguments; a thread with a flag of the mask returns at once; `return x;` of a `bool` kernel is
    `{ kgenExitCond = x; break; }` of a `do{...}while(false)` whose epilog sets the flags. `*p`, `p->x` of payload are
    `p[tid]` (shared rewriter, `needFakeOffset` is set by the control function rewriter of CUDA), a payload pointer passed
    to a function is `(p + tid)` (`CudaRewriter::VisitCallExpr_Impl`; app 20 gave a noisy image of blocks without it:
    `rndFloat4_Pseudo(a_gen)` of all threads used one generator). Kernels which trace rays with a not composed
    acceleration structure are OptiX raygen programs (019, apps 07, 16, 17, 20).
  - `-megakernel 1` with an RTV control function is an error of kslicer for CUDA (the next part of this stage).
  - Tests: CMakeLists.txt and main.cpp of apps 07, 16, 17, 20 got `USE_VULKAN`/`USE_CUDA` (as app 18), main.cpp of 019
    the CUDA factory; 019 got the variant `cuda_cs` (software ray tracing, `-composInterface ISceneObject
    -composImplementation BFRayTrace`); `tests_common.cmake` adds `RayTracing` for tests with OptiX kernels. Skips removed:
    018, 019, 051, 057, 067, 099, 100, apps 01-03, 07, 16, 17, 20, 21; new reasons (C7): apps 10, 13, 26.
    `python3 ktest.py -b cuda -s all`: 152 OK (11 WARN, the same as Vulkan), 7 SKIP; `compute-sanitizer`: 0 errors.
  723 runs of `-b slang,glsl,ispc,cuda -s all` (`ktest_logs/20261224_132601`): Slang, GLSL and ISPC have the same statuses
  as `ktest_logs/20261224_122727`, the 15 CUDA variants above and the new `cuda_cs` of 019 pass. main.cpp of 007, 018,
  019: the CPU implementation is created only if no other one was (`if(pImpl == nullptr)`): the `else` of the last `#if`
  branch replaced the Vulkan implementation when `USE_ISPC` was defined too.
- 2026-12-24: stage 9, the megakernel part (`-megakernel 1`) and the speed of the wavefront.
  - Megakernel: `<Func>Mega` (KernelInfo of `joinToMegaKernel`, as for Vulkan and ISPC) is a `__global__` kernel (or an
    OptiX raygen program if it traces rays) whose body is the control function of one thread; its thread indices are
    computed from the launch and checked with `iNumElementsX/Y/Z`, there are no thread flags. The kernels it calls are
    `__device__` functions of one thread (`SubkernelsCUDA`: `Subkernels` of all megakernels, each written once, in both
    `.cu` files); in them pointers to locals of the control function stay pointers (`*p`, `p->x`: `CudaRewriter` and the
    shared `FunctionRewriter2`, where Slang and GLSL make them references). The host wrapper is `<Func>Mega(...)` (not
    `<Func>(...)`, which would hide the control function), `<Func>Body` is one call of it. `IsWaveRTV` of kernels:
    the mask of thread flags only for wavefront kernels.
  - Wavefront: payload arrays are members of the class (`m_<Func>Payload`, `kslicer_cuda::payload_vector`: allocated by
    the first call, grows, zero filled for each call as constructors of LiteMath types) instead of `local_vector` of each
    call: `cudaMalloc`/`cudaFree` of all arrays for each pass made it slow (app 07: 1668 ms ==> 340 ms for 100 passes,
    Vulkan 1260 ms; app 20: 445/520 ms ==> 144/223 ms, Vulkan 160/214 ms; megakernel: 145 ms and 48/73 ms).
  - Output buffers of RTV control functions are zero filled after allocation, as on Vulkan (`needToClearOutput`): apps 03
    and 07 add to `out_color` and read memory of an earlier allocation (the old code passed because new memory of the
    driver was zero).
  - Tests: `"megakernel": true` for the `cuda` variants of RTV tests (app 02 no longer sets `-megakernel 0`), new
    `cuda_async` variants of 019 and 067. `-b cuda -s all`: 172 OK, 14 SKIP; 750 runs of `-b slang,glsl,ispc,cuda -s all`
    (`ktest_logs/20261224_140101`): Slang, GLSL, ISPC have the statuses of `ktest_logs/20261224_132601`. Not done:
    persistent threads (`-persistent 1`).
- 2026-12-24: the new HydraCore3 (`DefferedShading_V1`, gml_private) on CUDA, megakernel and wavefront, hardware ray
  tracing with OptiX; configs `kmake/ds_mega_cuda.json`, `kmake/ds_wave_cuda.json`, CMake `-DUSE_CUDA=ON`.
  - Translator: `megakernelPrePass` (checks of the wavefront pass before the megakernel are not reported), zero
    initializers of payload locals, `using float4 = float4;` of user code is not copied (`IsLiteMathSelfAliasCUDA`),
    the final overrider of a virtual function in all kernels (one `.cu`: `RandomGenId` of `Integrator` and
    `Integrator_BPT` were both defined), constants as device variables (`KSLICER_DEV_VAR`: `std::max(x, EPS)` takes a
    reference), OptiX launch parameters as bytes (`int2` arguments have constructors), `kslicer_add_cuda` for a static
    library. Vulkan: layout `static_assert`s only for structs which are copied to the device (CamParameters of Hydra is
    smaller under `KERNEL_SLICER`). RayTracing: `cbvh_fat` with HALFFLOAT and CUDA_MATH.
  - `KSLICER_CUDA_FAST_MATH` (nvcc `--use_fast_math`), ON by default (the user: Vulkan is the main back end, its shaders
    use relaxed precision): path tracing of Hydra is 1.4-2.2 times faster, the images are the same.
  - Race in the CUB `ReduceAdd`: several calls in a kernel share `TempStorage`, a barrier was missing (045 failed in
    about 8 % of runs).
  - Speed, RTX 4090, 11 scenes of `scenes/benchmark`, `mispt`, 1024 spp, relative to the Vulkan megakernel: CUDA
    megakernel 1.08 (geometric mean; 0.56 Classroom ... 1.99 Staircase 2: faster with 1-3 lights, 1.7-2 times slower with
    many lights), the same with IEEE math 1.82, CUDA wavefront 2.19 (memory bound). PSNR against Vulkan 40-69 dB.
    Probable reason (GPU counters are not accessible, ERR_NVGPUCTRPERM): `optixTrace` is a continuation call, live
    state of the raygen program goes to the stack (up to 352 bytes), Vulkan ray query is inline.
  - Tests: CUDA builds compile `LiteMath/Image2d.cpp` themselves. The prebuilt `tests_common` is compiled without
    `CUDA_MATH`, and there `LiteImage::Sampler` has another layout (float4 is aligned to 4, not 16), so the CPU
    reference of 066 sampled with NEAREST instead of LINEAR. Only a `-b cuda` run showed it: in a run with several
    back ends ktest takes the CPU image of the Vulkan build.
- 2026-12-24: stage 10, step 1 (prototype): `templates_cuda/kslicer_cuda_raster.h` (port of the core of `raster.h`,
  kernels `SetupKernel`, `CountPairsKernel`, `WritePairsKernel`, CUB scan and stable radix sort, `TileRangesKernel`,
  `RasterKernel`, `ClearKernel`; float math with `__fmul_rn`-style intrinsics, so `--use_fast_math` and FMA contraction do
  not change results) and `apps/LiteMathAux/raster_test_cuda` (random scenes: sizes 1x1 to 700x500, all triangle sizes,
  clipping by near/far/guard band, vertices on tile borders and pixel centers, degenerate triangles, cull modes, front
  faces, FILL/LINE/POINT, depth compare ops incl. a second pass with EQUAL, depth only draws, blending NONE/ALPHA/ADD,
  viewports out of the image; targets RGBA32F, RGBA32_UINT, RGBA8 and D32). 300 scenes and 6 large ones (200k-600k
  triangles per draw, several batches) are equal to the C++ `LiteRS` bit for bit (all targets and depth); mutations of the
  top-left rule, of the order of triangles, of blending and of the line DDA are detected; `compute-sanitizer` memcheck
  and racecheck: 0 errors. The C++ reference runs with `cpu.multithreaded = false`: its multithreaded mode clips DDA
  lines by bins of 64x64, the GPU clips them by the scissor (as the single threaded C++).
  The host waits for the GPU once per batch of a draw: it reads the number of (tile, triangle) pairs and of triangles
  of clipping to size buffers and the radix sort (an internal read of sizes, not of draw counts). **[agreed]** the user
  keeps this read in the first version (simplicity and correctness first); buffers of fixed capacity with an overflow
  flag or an own binning without sizes on the host are for stage 11 (CUDA Graphs) or if measurements show the wait.
- 2026-12-24: stage 10, steps 2 and 3 (translator, templates, tests). VS/PS kernels are allowed for CUDA; they are not
  kernels of the CUDA code but device functions (`AllMemberFunctions`), graphics kernels are removed from the kernel lists
  in `CudaCodeGen::GenerateHost`. `AddGraphicsToCUDAJson` (graphics_pipeline.cpp) gives `GPPipelinesCUDA` (targets by
  format: `Image2D<float4>` RGBA32F, `Image2D<uint32_t>` RGBA8, `Image2D<uint4>` raw, depth `Image2D<float>`) and
  `GPDrawsCUDA` (varyings `V` or `kslicer_rs::WithFlat<V, F>`, `kslicer_rs::NoVaryings` for depth only draws, PS output,
  additional VS arguments: scalars and LiteMath types, a struct is an error). `gen_class.cu`: `Targets_<pipeline>`
  (surfaces of the `image_storage` of stage 6), `Shaders_<draw>` (`VS(tri, corner)` computes the vertex and instance id,
  reads the index buffer, calls the VS; `PS` calls the PS) and `Launch_Clear_<pipeline>`, `Launch_<draw>`; the host class
  has `Clear_<pipeline>()` and `<draw>([indices, ]count[, instCount], args...)`, which read the state of the host
  `LiteRS::Pipeline` (`kslicer_rs::MakeState`) at each draw; `MainFunctionRewriterCUDA` rewrites `LiteRS::Clear/Draw*` into
  them (index buffer: `m_vec_dev.data() + offset`). `kslicer_cuda_raster.h` is copied to the generated folder; the host
  compiler sees only its types and `MakeState` (`__CUDACC__`). Counts which read data of the class
  (`uint32_t(m_vec.size())`, `m_num`: indirect draws of Vulkan) are computed on the device by `kslicer_DrawCounts` and
  read back by `ReadDrawCounts` before the draw (the user chose this over an analysis of which members kernels change,
  which was simpler to implement but not obvious: CUDA must behave as Vulkan). Also: namespace aliases of LiteMath/LiteNN of user code (`namespace lm = LiteMath;`) are copied into the
  namespace of the kernels (081). Test 113 got the CUDA branch in its own CMakeLists.txt. Results: 080, 081, 083-087,
  103, 113 OK in `cuda` and `cuda_async` (080, 085-087 equal to the CPU images bit for bit); `compute-sanitizer` memcheck
  and racecheck on 080, 085, 103, 113: 0 errors; `-b cuda -s all`: 190 OK (13 WARN), 14 SKIP, no changes in other tests; `-b slang,glsl,ispc` of 080-087,
  103, 113: all OK.
- 2026-12-24, stage 10, step 4: apps 31-36 on CUDA (`cuda` and `cuda_async` variants; CMake option `USE_CUDA`,
  factory in `main.cpp`). Fixes: an element of an image read in a member expression (`m_gAlbedo[int2(x, y)].w`, app 33)
  is the proxy `texel_ref` on the device, so `CudaRewriter` wraps it into `kslicer_cuda::texel(...)` (the value for a
  proxy, the argument itself otherwise); `kslicer_cuda_raster.h` has no device part in OptiX programs
  (`KSLICER_OPTIX_PROGRAMS`: CUB does not compile to OptiX IR, app 36). Images against CPU: 33 (AO), 34 (large) equal bit
  for bit, 32, 33, 34, 35 differ by 1 in a few pixels, 31 by 1 in 1.2% of pixels (texture filtering, fast math); 36: 43
  pixels (edges of ray traced reflections; Vulkan: 656). App 34 (RTX 4090, ms of execution, 20 runs; small: 1M
  triangles, medium: 19k, large: 32 full screen):

  | size | scene  | C++ (CPU) | Vulkan | CUDA |
  |------|--------|----------:|-------:|-----:|
  | 512  | small  | 38.5  | 0.59 | 2.88 |
  | 512  | medium | 17.9  | 0.57 | 0.19 |
  | 512  | large  | 11.3  | 0.57 | 0.65 |
  | 1024 | small  | 61.4  | 0.65 | 2.70 |
  | 1024 | medium | 34.0  | 0.52 | 0.23 |
  | 1024 | large  | 44.6  | 0.69 | 2.05 |
  | 2048 | small  | 57.6  | 0.76 | 2.75 |
  | 2048 | medium | 25.0  | 0.72 | 0.43 |
  | 2048 | large  | 106.0 | 1.10 | 7.72 |

  Preliminary: CUDA is 13-150 times faster than the C++ rasterizer, faster than Vulkan on medium triangles, 4-5 times
  slower on 1M small triangles (setup, binning, per batch read of sizes) and up to 7 times slower on large triangles
  (fill rate of a software rasterizer without hierarchical tile tests: step 6). `-b cuda -s all`: 202 OK (13 WARN),
  14 SKIP, no changes in other tests; `-b slang,glsl,ispc` of apps 31-36: 44 OK.
- 2026-12-24, stage 10, step 5: `compute-sanitizer` memcheck, racecheck, initcheck, synccheck on apps 31, 32, 33:
  0 errors (080, 085, 103, 113 in step 2). `raster_test_cuda` got `--overlap` (1-3 draws of 100k-1M medium and large
  triangles over an image of 16x16 to 256x256, blending ALPHA or ADD, no depth test: every pixel depends on the order
  of triangles, the `uint4` target keeps the id of the last one) and `--repeat N` (every scene is rendered N times on
  GPU, every image is compared). Equal to C++ `LiteRS` bit for bit (all targets and depth): 100 overlap scenes x 5 runs,
  30 large scenes (200k-600k triangles per draw) x 3 runs, 3000 random scenes x 2 runs. A collage of apps 31-36 (C++,
  Vulkan, CUDA, difference) was shown to the user.
- 2026-12-24, app 37 (`37_gp_flying_objects`, request of the user: a demonstration that the CUDA rasterizer works):
  app 36 with animation, objects fly over the ground (circles, swinging, spinning), the camera flies around, the TLAS
  is rebuilt every frame (`ClearScene`, `AddInstance`, `CommitScene`) and the changed data are copied by
  `UpdateMembersPlainData()` / `UpdateMembersVectorData()`. CUDA did not override them: the generated class now does
  (`UpdatePlainMembers`, `UpdateDeviceVectors`, `UpdateDeviceImages`; images and textures are uploaded by the new
  `UpdateDeviceImages()`, not by `UpdateDeviceVectors()` any more, `CommitDeviceData()` calls both). ktest: slang, glsl,
  ispc, cuda, cuda_async OK (`--test`: 3 frames at 0, 2 and 4 seconds). FullHD, 300 frames, ~50M triangles per frame
  (300 bunnies of 144k triangles, 300 teapots): Vulkan 55 FPS (18 ms per frame with the TLAS rebuild and copies),
  CUDA 5.2 FPS (190 ms of `Render`), frames of Vulkan and CUDA differ in 0.06-0.18% of pixels (edges of shadows and
  reflections). Videos (10 s, FPS on the frames, split screen Vulkan | CUDA) were made by ffmpeg for the user, they
  are not in the repository.
- 2026-12-24, stage 10, step 6 (first optimization, chosen by the user): the bounding box of a filled triangle is
  reduced to the pixels whose centers are in it, so a small triangle between pixel centers is culled in setup, before
  binning (LINE/POINT keep the old box). Images do not change (`raster_test_cuda`: 300 scenes x 2, 4 large, 3 overlap
  scenes equal to C++ bit for bit; frames of app 37 as before). App 37, FullHD, ~63M triangles: CUDA 193 -> 77 ms per
  frame (5.2 -> 13 FPS), `RasterKernel` 116 -> 13 ms; now `SetupKernel` (VS of 3 corners of every triangle) takes
  39 ms. A separate VS pass and a small triangle path are not done (user: they are not simpler, a VS pass needs more
  memory). The ktest run is done by the user.
