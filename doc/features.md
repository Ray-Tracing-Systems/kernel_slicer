# Feature status

This page shows what the translator supports on each back end and where to see an example. It is
kept up to date by the developers: when you add, fix or break a feature, update its row (see
[Maintaining this page](#maintaining-this-page)).

The translator supports LLVM/Clang 17 (default) and 22.1 (`KSLICER_USE_LLVM22=ON`);
see [build instructions](build.md#optional-llvmclang-221-configuration).

Every feature has a short **ID**. IDs are stable: they are used to refer to features from tests,
configs and issues. Do not rename an ID; if a feature is split, add new IDs and keep the old one.

A program may list the features it needs in its `kmake.json`:

```jsonc
"requireFeatures" : ["scan", "rt_query_hw"]
```

kslicer reads this page at run time and stops with an error if the selected back end does not
support one of the features (❌) or its status is unknown (❔). For 🟡 and 🧪 it prints a warning.
Without `requireFeatures` nothing is checked. If this page is not found (kslicer is started outside
the repository without `-selfdir`), kslicer prints a warning and continues. Because kslicer parses
this page, the format of the tables (the `ID` column, back end column names, marks) must be kept.

| Mark | Meaning |
|------|---------|
| ✅ | supported, covered by tests |
| 🟡 | partially supported, see the note |
| 🧪 | experimental: works in the listed tests, may change or break |
| ❌ | not supported |
| ❔ | unknown: not implemented on purpose, not tested |

Back ends: **Slang** (`-shaderCC slang`, main), **GLSL** (`-shaderCC glsl`, legacy), **CUDA/HIP**
(`-shaderCC cuda`, `hip`, `musa`, experimental), **ISPC** (`-shaderCC ispc`, CPU, experimental).
WebGPU and clspv are not listed: they are too experimental or outdated. See
[concepts.md](concepts.md#back-ends).

Tests are in `apps/tests/NNN_*` (written below as `NNN`) and samples in `apps/NN_*` (written as
`app NN`).

Last full check: 2026-11-05, `python3 ktest.py -b slang,glsl,ispc -s all` on AMD Radeon 8060S
(RADV). Every Slang and GLSL mark is backed by a variant in the `ktest.json` of the listed tests;
known failures are variants with `"skip"`. The CUDA/HIP column: `python3 ktest.py -b cuda -s all` on NVIDIA
GeForce RTX 4090 (CUDA 12.9), 2026-12-24; every test and sample has a `cuda` variant except setters, causes of the skipped ones are in
[cuda_plan.md](cuda_plan.md) (C2–C17); HIP was not checked. The `cuda` variants test the default simple synchronous code;
44 tests and samples also have `cuda_async` variants (`-cuda_async 1`, streams).

## 1. Functional and hardware features

### Patterns and execution

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `ipv` | IPV kernels `kernel1D_/2D_/3D_` (parallel `for`) | ✅ | ✅ | ✅ | ✅ | 048, 043, app 05, app 25, app 30 |
| `rtv` | RTV kernels `kernel_` (code of one thread, payload between kernels) | ✅ | ✅ | 🧪²¹ | 🧪¹⁰ | 051, 067, app 01, app 07 |
| `bev` | Block Expansion kernels `kernelBE1D_` with shared memory | 🧪 | 🧪 | 🧪 | 🧪 | 030, 092, 093, 094 |
| `bev_nested` | Block Expansion: `[[parallel]]` loops inside ordinary loops and `if` of the block, variables of the block (each GPU thread has its own copy, statements that write memory are executed by one thread) | 🧪 | 🧪 | 🧪 | 🧪 | 092, 093, 094 |
| `bev_2d` | Block Expansion 2D: `kernelBE2D_` with `template<uint bsizeX, uint bsizeY>`, 2D parallel loops (two nested `[[parallel]]`, the order of dimensions as for `kernel2D_` and `-reorderLoops`), 2D arrays of the block | 🧪 | 🧪 | 🧪 | 🧪 | 096 |
| `bev_atomics_shared` | Block Expansion: `InterlockedAdd` on arrays of the block (shared memory) in parallel loops; ISPC: `atomic_add_local` for arrays of the block, `atomic_add_global` for buffers | 🧪 | 🧪 | 🧪 | 🧪 | 097 |
| `megakernel` | One shader per control function (`-megakernel 1`) | ✅ | ✅ | 🧪²¹ | 🧪¹⁰ | 057, 067, app 07, app 20 |
| `persistent_rays` | Persistent rays in RTV megakernels (`-persistent 1`) | 🧪 | 🧪 | ❌²¹ | ❔ | — ⁰ |
| `indirect_dispatch` | Dispatch size computed on GPU (loop bound is a class member) | ✅ | ✅ | ✅ | ✅ | 059, 057 |
| `reorder_loops` | `-reorderLoops YX` for 2D kernels | ✅ | ✅ | ✅ | ✅ | 059, app 05, app 24 |
| `subgroups` | Subgroup operations in reductions (`-enableSubgroup`), any subgroup size (also smaller than 32: llvmpipe, Intel) | ✅ | ✅ | ✅ | ❔ | app 04, 055, 102 |
| `timestamps` | GPU time of kernels, `GetExecutionTime` (`-timestamps 1`) | ✅ | ✅ | ✅ | ❔ | app 05, app 28 |
| `setters` | Setter functions that pass GPU objects to the class (`[[kslicer::setter]]`). **Deprecated** (2026-12-22): not supported on any back end and will be removed together with its tests; until then Slang and GLSL still generate it | ❌ | ❌ | ❌ | ❌ | 004, 005 |
| `composition` | Main class with composed classes (`composClasses`) | ✅ | ✅ | ✅ | ✅ | 018, 019 |
| `composition_inheritance` | The composed implementation is derived from base classes (data, functions and virtual overrides are merged up to the interface) | ✅ | ✅ | ✅ | ✅ | 099 |
| `composition_virtual_overloads` | Overloaded virtual methods in composed classes, including calls between overloads and overrides reached from base class methods | ✅ | ✅ | ✅ | ❔ | 100 |
| `update_plain_data` | `UpdateMembersPlainData()`: upload only POD members | ✅ | ✅ | ✅ | ✅ | 068, app 37 |
| `update_vector_data` | `UpdateMembersVectorData()`, `UpdateMembersTextureData()`: upload member vectors / images and textures again (every frame of an animation), without re-allocation of device memory when sizes do not grow | ✅ | ✅ | ✅ | ✅ | app 37 |
| `commit_appended` | `CommitAppendedData()`: upload only appended elements (`appendGroups`) | ✅ | ✅ | ✅ | ❔ | 064, 065 |

⁰ No test yet. See [concepts.md](concepts.md#execution-strategies-from-one-source).

¹⁰ ISPC, RTV: with `-megakernel 1` the control function is one ISPC function of a thread, OpenMP threads process chunks of
`-ispc_mega_chunk` threads; with `-megakernel 0` (wavefront) the control function is executed on the host for chunks of
`-ispc_wave_chunk` threads, every kernel processes all threads of the chunk and payload is stored in arrays of the chunk.
Persistent rays are not supported. ISPC `float2`, `float3`, `int2`, ... take 16 bytes: member vectors of such elements and
of structures with such fields (also nested) are passed as copies in ISPC layout, POD members of such structures are converted
too (021); buffers of them passed by pointer from arguments of control functions are reported as an error (025): use scalars
or `float4`. Headers of `include/` written in C++ need `-ispc_process_include 1`.

²¹ CUDA, RTV: both modes. With `-megakernel 0` (wavefront) `<Func>Block` runs the control function on the host for all
threads at once: every kernel call is one launch for all threads, locals of the control function passed to kernels by
pointer are arrays of all threads in GPU memory (members of the generated class, zero filled for each call, as constructors
of LiteMath types), finished threads (`return`, `break` of a loop of kernels) are marked by flags and skipped by the next
kernels. With `-megakernel 1` the control function is one kernel `<Func>Mega`, each GPU thread executes all of it, the
kernels it calls are device functions of one thread. Kernels (or megakernels) which trace rays with a not composed
acceleration structure are OptiX raygen programs (`rt_query_hw`). Output buffers of RTV control functions are zero filled,
as on Vulkan. Persistent threads (`-persistent 1`) are not supported. Tests (both modes): 018, 019, 051, 057, 067, 099, 100,
apps 01, 02, 03, 07, 16, 17, 20, 21.

### Algorithms and service functions

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `reduction` | Reduction to a class member (`+=`, `min`, `max`, `LiteMath::min/max`), also over arrays (`m_arr[k] += x`, constant or computed `k`) | ✅ | ✅ | ✅ | ✅ | 003, 101, 102, 109, app 04 |
| `reduce_add` | `LiteMath::ReduceAdd` into a buffer | ✅ | ❌ | ✅ | ❔ | 045 |
| `scan` | `std::exclusive_scan`, `std::inclusive_scan` | ✅ | ✅ | ✅ | ✅ | 023, 024 |
| `sort` | `std::sort` with a lambda comparator | ✅ | ✅ | ✅ | 🟡¹² | 025, 026 |
| `memcpy` | `memcpy` between buffers in control functions | ✅ | ✅ | ❔ | ✅ | 057 |
| `append` | `m_vec.push_back(x)` inside kernels | ✅ | ✅ | ✅ | ❌ | app 08, 085, 086 |
| `atomics_int` | `InterlockedAdd` on `int`/`uint` | ✅ | ✅ | ✅ | ✅ | 041 |
| `atomics_float` | Float atomics (hardware `shaderBufferFloat32AtomicAdd`) | ✅ | ✅ | ✅ | 🟡¹³ | 042, 054, 045 |
| `atomics_float_emul` | Float atomics emulated with CAS (`-atomicf_emul 1`) | ✅ | ✅ | ❔ | ❔ | 042, 054, 056 |
| `hash_map` | `std::unordered_map` members; `clear()` in control functions (zero fill on GPU) | ✅ | ❌ | ✅ | ❔ | 055, 056 |
| `nn_coop_vec` | Small neural networks with cooperative vectors (`LiteNN`): single layers `LinearForward`, `LinearForward_ReLU`, activations `ReLU`, `LeakyReLU`; local float arrays used only by these functions, element reads and helper functions become fp16 cooperative vectors (`-litenn_coopvec`, on by default), so a chain of layers is as fast as `MLPForward4LeakyReLU`; the whole MLP `MLPForward4LeakyReLU` (4 hidden layers), several networks in one table (`m_layers.data() + first`) | 🧪¹ | ❌ | 🟡¹⁸ | ❌ | 071, 072, 073, 104, 105, 112 |
| `bev_nn_block` | `LiteNN::LinearForwardBlock` in block expansion kernels: a layer for a batch of vectors in shared memory; with `-coop_matrix 1` cooperative matrices 16x16x16 fp16/fp32 (`VK_KHR_cooperative_matrix`, Vulkan SDK 1.4.321 or newer; the syntax of SDK 1.4.313, `-coop_matrix_old_syntax 1`, is **deprecated**), without it an ordinary loop | 🧪 | ❌ | 🧪¹⁸ | 🧪 | 095 |

¹ Needs `VK_NV_cooperative_vector` (NVIDIA). Not available on the GPU of the last full check; 071, 072, 073, 104, 105, 112 were checked
separately on NVIDIA GeForce RTX 4090 (2026-12-20).
¹⁸ CUDA: kernels call the functions of `neural.h` themselves (they are `__host__ __device__`): ordinary loops with fp32
accumulation and fp16 rounding as on the CPU, without cooperative vectors or tensor cores; the weights and the table of
layers are uploaded as they are. `LinearForwardBlock` is a loop of the threads of the block, `-coop_matrix 1` is not used.
¹² ISPC: 026 works; 025 sorts `uint2` given by pointer from arguments of the control function, which has another layout in
ISPC (see ¹⁰).
¹³ ISPC: 042 works; 054 (`InterlockedAdd3f` is not declared for ISPC) and 045 (`ReduceAdd`) fail to compile.

### Data, memory and textures

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `ubo_layout` | POD members of any types and order in the UBO (padding); members of user struct types with `float3`/`float2` fields (`Camera m_cam;`): the UBO gets scalar layout | ✅ | ✅ | ✅ | 🟡¹⁴ | 009–015, 021, 111 |
| `struct_host_layout` | Structs whose C++ layout is neither std430 nor scalar layout (with `CUDA_MATH` `float2` is aligned by 8 bytes, `float4` and `float4x4` by 16, `float3` by 4): copies of structs in shaders get padding fields `kslicerPadN`, buffers and the UBO with them get scalar layout, aggregate initialization (`S s = {...}`, `{}`) gets zeros for padding fields; the generated Vulkan host code checks `sizeof`/`offsetof` of structs (`static_assert`), so kslicer must be run with the defines of the build | ✅ | ✅ | ✅ | ❔ | 114 |
| `fp64` | `double` | ✅ | ✅ | ✅ | ✅ | 016, 017 |
| `fp16` | `half` arithmetic and conversions | 🟡² | 🟡³ | ✅ | ❔ | 022, 053, 070 |
| `storage_8_16bit` | 8/16-bit types in buffers and UBO | ✅ | ✅ | ✅ | 🟡¹⁴ | 060, 053 |
| `buffer_reference` | Buffer device address (`-with_buffer_reference`) | ❌ | ✅ | ✅¹⁶ | ❔ | 039 |
| `textures` | Textures and samplers (`ITexture2D`, combined image sampler, `Image2D` + `Sampler` members); sampled `Image2D<uint32_t>` is RGBA8_UNORM on GPU; images read without sampler are sampled images (`Texture2D` / `texture2D` + `texelFetch`) | ✅ | ✅ | 🟡¹⁹ | 🟡⁸ | 006, 007, 008, 115, app 14, app 15, app 20, app 31 |
| `image_storage` | Writable images (`Image2D<T>` written by kernels); output (non-const) `Image2D` arguments of control functions are read back | ✅ | ✅ | ✅¹⁹ | 🟡⁸ | 066, 115, app 33 |
| `half_textures` | Textures stored in half precision (`-halfTex 1`) | ❌ | ✅ | ❌ | ❔ | 066, app 14 |

² 053 and 070 work, 022 (`-forceEnableHalf`) fails to compile.
³ 022 and 070 work, 053 (`as_half`/`bit_cast`) fails to compile.
¹⁶ CUDA: the option does nothing, vectors are device pointers anyway.
¹⁴ ISPC: 009–012, 015, 021 and 060 work; 013, 014 (`float4x4` indexing `m[i][j]`) and 053 (half) fail to compile.
⁸ ISPC: `Image2D` members of the class (`m_img[int2]` read and write, `sample` of `Image2D<uint32_t>` and
`Image2D<float4>` with a `Sampler` member, LINEAR, TILED4x4 and TILED4x4_BINS layouts, `apps/LiteMathAux/LiteImageISPC.h`): app 31,
app 33. Arrays of textures `std::vector<std::shared_ptr<ICombinedImageSampler>>` (and of `const ICombinedImageSampler*`):
`m_textures[id]->sample(uv)` for `Image2D<uint32_t>` (also sRGB), `Image2D<float4>`, `Image2D<float>` of LINEAR layout: 007. Images as
kernel arguments and `ITexture2D` are not supported.
¹⁹ CUDA: hardware textures: a CUDA array for each image with a surface object (`img[int2]` read and write) and texture objects
for `sample` (one for each `Sampler` member of the class: the sampler of `sample` must be a member). `Image2D` members and
arguments of kernels and control functions (copied by `<Func>GPU`; with `-cuda_async 1` by the CPU version `<Func>`, `<Func>Cmd`
takes images of members only), `ICombinedImageSampler` members (`std::shared_ptr` or pointer) and vectors of them. Formats:
`float`, `float2`, `float4`, `uint32_t`/`uchar4` (RGBA8, also sRGB), `ushort4`, `uint16_t`, `uint8_t`, `uint4`; layouts of the
host are converted to rows. `img[c].x` (a member of a texel of a non-const image) does not compile; `ITexture2D` and `-halfTex`
are not supported. App 20: textures in RTV kernels.

### Graphics pipeline

Vertex and pixel shaders `kernelVS_/kernelPS_` with `LiteRS` commands in control functions
(`apps/LiteMath/raster.h`, compatibility include in `apps/LiteMathAux/raster.h`, plan: [graphics_pipeline_plan.md](graphics_pipeline_plan.md)). Vulkan 1.0 by default, Vulkan 1.3 with `-gp_dynamic_rendering 1`; tests check both. ISPC: vertex and pixel shaders and
rasterization of 4x4 blocks in ISPC, triangle setup and binning in C++ (`LiteRS::DrawBackend`).
CUDA: a software rasterizer on GPU (`templates_cuda/kslicer_cuda_raster.h`, a port of `raster.h` with the same fixed point
setup, clipping and interpolation: the same images as the C++ code for the same output of vertex shaders), stage 10 of
[cuda_plan.md](cuda_plan.md); vertex and pixel shaders are device functions, a draw is a sequence of kernels and reads the
sizes of its buffers once for every batch of triangles, so draws can not be captured into CUDA graphs.

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `gp_draw` | `LiteRS::DrawTriangles` with VS and PS, render targets, depth test, `LiteRS::Clear` | ✅ | ✅ | ✅ | ✅ | 080, 081, app 32, app 34 |
| `gp_indexed` | `LiteRS::DrawIndexedTriangles` (index buffer is a member vector or its part from an offset: `m_vec.data() + off`, `&m_vec[off]`; calls of one shader pair may use different index buffers) | ✅ | ✅ | ✅ | ✅ | 081, 084, app 31, app 32, app 34, app 35, app 36 |
| `gp_instanced` | `LiteRS::DrawInstancedTriangles`, `LiteRS::DrawIndexedInstancedTriangles` (instance id is the second argument of VS), also depth only; instances are processed in batches of bounded memory | ✅ | ✅ | ✅ | ✅ | 083, 084, app 35, app 36 |
| `gp_indirect` | Indirect draws: counts of `LiteRS::Draw*` which read data of the class (POD members, elements of member arrays, `m_vec.size()`, expressions of them and constants) are computed on GPU right before the draw (`vkCmdDraw[Indexed]Indirect`); counts from local variables and arguments of the control function give ordinary draws | ✅ | ✅ | ✅²² | ✅ | 085, 086, 087, app 31, app 35 |
| `gp_depth_only` | Depth only pass (VS without PS), shadow map read in PS | ✅ | ✅ | ✅ | ✅ | app 32 |
| `gp_mrt` | Several color targets (PS returns a struct of `float4`) | ✅ | ✅ | ✅ | ✅ | app 33, app 36 |
| `gp_hybrid_rt` | Draw calls and ray queries in one class (G-buffer pass, then ray traced shading); control functions with draw calls only | ✅ | ✅ | ✅ | ✅ | app 36, app 37 |
| `gp_textures_in_ps` | Texture with sampler in pixel shader | ✅ | ✅ | ✅ | ✅ | app 31 |
| `gp_dynamic_rendering` | Vulkan 1.3 dynamic rendering and extended dynamic state (`-gp_dynamic_rendering 1`) | ✅ | ✅ | ❌ | ❌ | 080, 081, 083, 084, app 31, app 32, app 33, app 35 |
| `gp_namespaces` | `LiteRS` and `LiteMath` names with and without namespace (`using`, namespace alias, argument dependent lookup) | ✅ | ✅ | ✅ | ✅ | 081 |
| `gp_resize` | `ResizeGraphicsTargets()` after host image resize, before recording commands; preserves scene buffers and updates target descriptors | ✅ | ✅ | ❌ | ❔ | 080 |
| `gp_raw_uint4` | Raw `Image2D<uint4>` attachments (`RGBA32_UINT`), `uint4` pixel outputs, mixed float/uint MRT and `clearUintColor`; integer attachments ignore blending | ✅ | ✅ | ❌ | ❌ | 082 |
| `gp_flat_varyings` | Not interpolated data of shaders: `VS(..., V* a_out, F* a_flat)`, `PS(const V& a_in, const F& a_flat)`; fields of `F` (`int`, `uint`, `int2-4`, `uint2-4`, float types) are taken from the first vertex of a triangle (Vulkan provoking vertex), also after clipping; integer fields in `V` are an error | ✅ | ✅ | ✅ | ✅ | 103 |
| `gp_polygon_mode` | `LiteRS::Pipeline::polygonMode` (`FILL`, `LINE`, `POINT`, wireframe and points of triangles after culling): baked into Vulkan pipelines (`fillModeNonSolid`, point size 1), `ResizeGraphicsTargets()` recreates them after a change; Vulkan lines may differ from the DDA of LiteRS by one pixel; ISPC draws lines and points by C++ LiteRS; CUDA draws them as LiteRS | ✅ | ✅ | ✅ | ✅ | 113 |

²² CUDA: there is no indirect launch, so a small kernel computes the counts which read data of the class (the same
expressions as for Vulkan), the host reads them back and waits for them, then draws as usual. Draws with such counts can
not be captured into CUDA graphs; a draw on the device without the wait is planned with the indirect draw of stage 11.

### Ray tracing and virtual functions

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `rt_query_hw` | `ISceneObject::RayQuery_*` with hardware ray queries | ✅ | ✅ | 🟡²⁰ | 🧪⁵ | 019, 065, app 16, app 18, app 36 |
| `rt_bvh_sw` | Software BVH traversal compiled from C++ | ✅ | ✅ | ✅²⁰ | ❔ | 046, 065, app 18 (CUDA: `kmake_sw.json`) |
| `rt_pipeline` | Vulkan ray tracing pipeline (`-enable_ray_tracing_pipeline 1`) | ❌ | ✅ | ❌ | ❌ | 035, 036, 037, app 17 |
| `rt_custom_prim` | Custom primitives with a C++ intersection function | 🟡⁶ | ✅ | 🟡²⁰ | ❔ | 046, 035–038 |
| `rt_instances` | Instanced scenes | 🟡⁷ | ✅ | ✅²⁰ | ✅ | app 16, app 17, app 36, app 37 |
| `rt_scene_append` | Adding meshes and instances to a scene on the fly | ✅ | ✅ | ✅²⁰ | ❔ | 065 |
| `rt_tlas_rebuild` | Animated instances: the host rebuilds the top level acceleration structure every frame (`ClearScene`, `AddInstance`, `CommitScene`), BLAS of meshes stay | ✅ | ✅ | ✅ | ✅ | app 37 |
| `virtual_func` | Virtual function hierarchies in kernels | ❌ | ✅ | 🧪¹⁷ | ❔ | 069, app 10, app 13, app 27 |
| `callable_shaders` | Virtual functions as callable shaders (`-enable_callable_shaders 1`) | ❌ | ✅ | ❌ | ❌ | app 26, app 27 |

⁵ With Embree on the CPU: IPV kernels (app 18, app 36) and RTV kernels (app 07).
⁶ The current interface (046) works; the older `-intersectionShader` configs (035–038) fail to compile.
⁷ app 16 and app 36 work, app 17 needs `rt_pipeline`.
²⁰ CUDA: software ray tracing through composition (`"composClasses"`: `BVH2CommonRT`, or a C++ class with an
intersection function as `BFRayTrace` of 046): 046, 065 (`CommitAppendedData`), app 18 (with `kmake_sw.json`; the generated
class replaces an implementation of `m_pAccelStruct` of another type, e.g. Embree, by `BVH2CommonRT`). Hardware ray tracing
with OptiX (CUDA only, not HIP; needs the OptiX SDK headers, see `apps/kslicer_cuda.cmake`): kernels which use a not composed
acceleration structure become raygen programs of `<name>_optix.cu`, the generated class wraps the scene of the user in
`RTX_Proxy` with `OptixRT` (`CrossRT_optix`, linked only to classes with such kernels): 065 (`kmake_hw.json`), app 18 (`kmake.json`), triangle meshes only
(custom primitives of 046 `kmake_rq.json` are an error), no block expansion, reductions or indirect dispatch in such kernels.
RTV kernels with OptiX (stage 9): 019, apps 07, 16, 17 (instances; `-enable_ray_tracing_pipeline 1` of app 17 makes no
difference on CUDA: its kernels are raygen programs anyway), 20. 035–038 wait for the pointer to the composed class in virtual
functions (C7), app 36 for the graphics pipeline (stage 10).
¹⁷ CUDA: experimental support (the dispatch by `m_tag` and the copying of objects may change). 069 (a vector of objects) and app 27 (a vector of pointers to objects of different size) work; not yet (C7 of
`doc/cuda_plan.md`): a virtual function which calls a virtual function of another object (app 10: illegal instruction, the
call goes through the table of the host), the main class passed to virtual functions (apps 13, 26).

## 2. C++ language features

These rules apply to kernels and to the functions they call. On the host side (control functions
and other code) any C++ is allowed, as far as `TINYSTL/` declares it (`printf` and the `<cstdio>` family are declared,
test 109); other host-only code should be placed under `#ifndef KERNEL_SLICER`.

| ID | Feature | Slang | GLSL | CUDA/HIP | ISPC | Tests and samples |
|----|---------|:-----:|:----:|:--------:|:----:|-------------------|
| `member_func` | Calling non-kernel member functions of the main class | ✅ | ✅ | ✅ | ✅ | 044, app 18 |
| `free_func` | Free `static`/`inline` functions, forward declarations | ✅ | ✅ | ✅ | ❔ | 058 |
| `struct_pod` | Structs of POD fields, aggregate initialization | ✅ | ✅ | ✅ | ❔ | 020 |
| `struct_member_func` | Member functions of user structs (`const`, modifying, `static`), free functions called from them; methods not called from kernels (host-only code) are not copied to shaders | ✅ | ❌ | ✅ | ❔ | 061, 107, 108 |
| `constructors` | Constructors of user structs, initializer lists, direct initialization `Ray ray(a, b, c);` | ✅ | ❌ | ✅ | ❔ | 040, 110 |
| `class_access` | User types declared with `class` and access specifiers (`public:`, `private:`) | ✅ | ❔ | ✅ | ❔ | 110 |
| `const_ref_locals` | Local constant references `const T& x = expr;` (a copy in Slang) | ✅ | ❔ | ✅ | ❔ | 110 |
| `default_member_init` | Default member initializers of structs | ✅ | ✅ | ✅ | ❔ | 075 |
| `ctor_params` | Constructor parameters of the main class of nested types (`Class::Mode`) passed to `Create..._Generated` | ✅ | ❔ | ✅ | ❔ | 111 |
| `inheritance` | The main class derived from base classes (`baseClasses`) | ✅ | ✅ | ✅ | ✅ | 034, 052 |
| `kernels_in_headers` | Kernels and control functions defined in headers (inline in the class, also of base classes) | ✅ | ❔ | ❔ | ❔ | 109 |
| `config_defines` | `defines` of the config are also defined in shaders: `#ifndef KERNEL_SLICER` blocks inside kernels (`assert`, debug code) are host-only | ✅ | ❔ | ❔ | ✅ | 109 |
| `bool_members` | `bool` members of the class and implicit conversions to `bool` | ✅ | ✅ | ✅ | ❔ | 079 |
| `cpp_constants` | `constexpr`, `static constexpr` locals, `INFINITY`, `std::nextafter`, C-style casts in constants | ✅ | ✅ | ✅ | ❔ | 079 |
| `default_args` | Default arguments of functions | ✅ | ✅ | ✅ | ❔ | 079 |
| `optional_out_ptr` | Optional output pointer parameters of functions: null arguments (`f(x, NULL)`, `float* oPdf = NULL`) and null checks in the body (`if(oPdf)`, `p != NULL`, `!p`) | ✅ | ❌ | ✅ | ❔ | 106 |
| `enum` | `enum` constants, also nested in structs and used with qualified names (`Shape::kBoth`) | ✅ | ✅ | ✅ | ❔ | 018, 019, 110 |
| `switch` | `switch` statements | ✅ | ✅ | ✅ | ❔ | 046, 050 |
| `implicit_casts` | Implicit conversions between scalar types | ✅ | ✅ | ✅ | ❔ | 032 |
| `litemath` | LiteMath vectors and matrices (`float4`, `float4x4`, `dot`, ...) | ✅ | ✅ | ✅ | ✅ | 031, 043, 050 |
| `complex` | `complex` numbers from LiteMath | ✅ | ✅ | ✅ | ❔ | 028 |
| `std_math` | `std::min`, `std::max`, `std::abs`, `std::sqrt`, ... (as declared in `TINYSTL/`) | ✅ | ✅ | ✅ | ✅ | 061, 046 |
| `loop_bounds` | Arbitrary start and end expressions of the thread loops | ✅ | ✅ | ✅ | ❔ | 001, 002 |
| `loop_break` | `break` out of a loop over kernels in an RTV control function | ✅ | ✅ | 🧪²¹ | 🧪 | 067, app 03 |
| `multi_loop` | Several consecutive thread loops in one IPV kernel | ✅ | ❌ | ✅ | ❔ | 063 |
| `kernel_locals` | Locals declared before the thread loop, used inside it | ✅ | ❌ | ✅ | ❔ | 062 |
| `threadlocal_array` | Local arrays, `[[threadlocal]]` for large ones | ✅ | ✅ | ✅ | ❔ | 033 |
| `vec_data_ptr` | Passing `m_vec.data()` of member vectors to kernels | ✅ | ✅ | ✅ | ✅ | 027 |
| `ptr_cast_args` | Pointer casts in arguments of kernel calls: `(T*)ptr`, `reinterpret_cast<const T*>(m_vec.data())`, `static_cast`; one buffer may be passed to a kernel several times with different element types (offsets are separate arguments) | ✅ | ✅ | ✅ | ✅ | 091 |
| `local_global_ptr` | Local pointers to buffers (`const float* p = a_in + off`) | ✅ | ✅ | ✅ | 🟡 | 047, 077 |
| `nested_global_ptr` | Pointers to buffers passed through several function calls | ✅ | ✅ | ✅ | ❔ | 074, 076 |
| `global_ptr_copies` | Automatic copies of functions called with different buffers | ✅ | ✅ | ✅ | ❔ | 078 |


**Not supported in kernels** on any back end: recursion; calling kernels from kernels and control
functions from control functions; `new`/`malloc`, local `std::vector` and `std::string`;
`std::function` and lambdas with captures (a lambda is allowed only as the comparator of
`std::sort`); exceptions; `printf`, `std::cout` and file I/O; pointer members of the class; nested
containers (`std::vector` inside a struct stored in the class).

## Maintaining this page

- When you add a feature, add a row with a new ID and at least one test or sample.
- When a feature starts or stops working on some back end, change its mark in the same commit. If
  a test variant gets `"skip"` in `ktest.json`, the mark of that back end must not stay ✅.
- Keep IDs stable and short (`snake_case`).
- Keep the table format: kslicer parses it for `requireFeatures` (rows start with `` | `id` | ``,
  header rows start with `| ID |`, columns are named `Slang`, `GLSL`, `CUDA/HIP`, `ISPC`).
- Mark a feature ✅ for a back end only if a test runs it there. After `python3 ktest.py -b
  slang,glsl,ispc -s all` update the date of the last full check above.
