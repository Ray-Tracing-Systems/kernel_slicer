# kslicer options and config files

kslicer takes its settings from the command line, from a JSON config file, or from both.

```bash
kslicer <input.cpp> [options]              # command line only
kslicer <config.json> [options]            # config file; command line options override it
kslicer -config <config.json> [options]    # the same
```

Every option has the form `-name value`. Exceptions: `-v` takes no value, and defines are written
as `-DNAME`. Boolean options take `0` or `1`.

kslicer loads its code templates relative to the current directory. Run it from the repository
root or pass `-selfdir <repository root>`.

## Most frequently used options

| Option | Meaning |
|--------|---------|
| `-mainClass Name` | Class to translate |
| `-shaderCC slang` | Back end, see [back ends](concepts.md#back-ends). Always set it: the built-in default is the outdated `clspv` |
| `-stdlibfolder TINYSTL` | Minimal standard library used for parsing |
| `-I<dir> ignore` | Headers from `<dir>` are used for parsing only (LiteMath, TINYSTL) |
| `-I<dir> process` | Functions and types from headers in `<dir>` are translated into shaders |
| `-DNAME` | Preprocessor define for parsing. `KERNEL_SLICER` is always defined during translation, so `#ifndef KERNEL_SLICER` hides CPU-only code from the translator |
| `-reorderLoops YX` | For 2D kernels written with `y` outer and `x` inner: makes `x` the fastest thread index. Always use it for images |
| `-megakernel 1` | Each RTV control function becomes one shader instead of a sequence of kernels |
| `-enable_ray_tracing_pipeline 1` | With `-megakernel 1`: use the Vulkan ray tracing pipeline instead of ray queries |
| `-timestamps 1` | GPU time of every kernel through `GetExecutionTime("kernel2D_Name", t)` |
| `-atomicf_emul 1` | Emulate float atomics with CAS on GPUs without `shaderBufferFloat32AtomicAdd` (Slang) |
| `-suffix _GPU` | Name of the generated class, factory function and shader folder (default `_Generated`) |
| `-selfdir <dir>` | Repository root, when kslicer is not started from it |

Complete command lines for every sample and test are in `.vscode/launch_slang.json` and
`.vscode/launch_glsl.json`.

## Command line options

### Input

| Option | Default | Meaning |
|--------|---------|---------|
| `<file>.cpp` | | Input source file. Several files may be given; they are merged into a temporary `<first>_temp.cpp`. Generated files are named after the first file |
| `-mainClass Name` | `TestClass` | Class to translate |
| `-stdlibfolder <dir>` | | Minimal standard library used for parsing; always `TINYSTL` from the repository |
| `-I<dir> ignore` | | Headers from `<dir>` are used for parsing only and are not translated into shaders (LiteMath, TINYSTL) |
| `-I<dir> process` | | Functions and types from headers in `<dir>` are translated into shader code. Headers next to the input file are always processed |
| `-ignore <file>` / `-process <file>` | | The same for a single header, as an exception to the folder rules |
| `-DNAME` | | Preprocessor define for parsing; also written to the merged temporary file. `KERNEL_SLICER` is always defined |
| `-cpp_include <file>` | | Extra `#include` line in the generated header |
| `-selfdir <dir>` | current dir | Repository root, used to find templates |
| `-v` | | Verbose output |

### Back end and output

| Option | Default | Meaning |
|--------|---------|---------|
| `-shaderCC <name>` | `clspv` | Back end: `slang` (main, Vulkan + Slang), `glsl` (legacy, Vulkan + GLSL), `cuda`, `hip`, `musa`, `cuda_slang`, `ispc`, `wgpu`, `clspv` (outdated). **Always set it** |
| `-suffix _Name` | `_Generated` | Suffix of the generated class (`MyClass_Generated`), of the factory function (`CreateMyClass_Generated`) and of the shader folder (`shaders_generated`) |
| `-shaderFolderPrefix <path>` | | Prefix of the shader path used by the generated host code to load `.spv` files |
| `-gen_gpu_api 1` | `0` | Additionally generate an interface `I<MainClass><Suffix>` with the GPU-specific API (`...Cmd` functions, buffer setters) that the generated class implements |
| `-timestamps 1` | `0` | GPU timestamps for every kernel; read them with `GetExecutionTime("kernel2D_Name", t)`: `t[0]` average, `t[1]` min, `t[2]` max in ms |
| `-pipelinecache 1` | `0` | Use a Vulkan pipeline cache when creating pipelines |
| `-gp_dynamic_rendering 1` | `0` | Graphics pipeline (`LiteRS`): Vulkan 1.3 dynamic rendering instead of render passes and framebuffers; cull mode, front face and depth state of `LiteRS::Pipeline` become dynamic state (read at every draw), blend mode stays baked into pipelines. The application must create the device with `<MainClass><Suffix>_ListRequiredDeviceFeatures()` |
| `-gp_optimal_layouts 1` | `0` | Graphics pipeline (`LiteRS`): render targets are in attachment layouts during draws (`COLOR_ATTACHMENT_OPTIMAL`, `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`), in `TRANSFER_DST_OPTIMAL` during `LiteRS::Clear` and in read-only layouts between commands (`SHADER_READ_ONLY_OPTIMAL`, `DEPTH_STENCIL_READ_ONLY_OPTIMAL`; a color target with storage usage stays in `GENERAL`) instead of `GENERAL` everywhere. Render passes change layouts with `initialLayout`/`finalLayout`, dynamic rendering with barriers in `Draw*Cmd`/`GPEndPassCmd`. It allows drivers to keep targets compressed and to use fast clears; RADV on RDNA3 compresses them in `GENERAL` too, so there it gives no speedup (measured). Tests: variants `*_ol`, `*_dr_ol` of 080-087 and apps 32-35 |
| `-coop_matrix 1` | `0` | Block expansion kernels: `LiteNN::LinearForwardBlock` with cooperative matrices 16x16x16, fp16 inputs and fp32 accumulation (`VK_KHR_cooperative_matrix`, Slang back end). Without the option every thread computes elements of the result with an ordinary loop, which works on any GPU. The application must create the device with `<MainClass><Suffix>_ListRequiredDeviceFeatures()`. Test 095 (variants `slang`, `slang_cm`). Needs Vulkan SDK 1.4.321 or newer (slang 2025.9) and Vulkan 1.3 |
| `-coop_matrix_old_syntax 1` | `0` | **Deprecated, will be removed.** With `-coop_matrix 1`: generate the syntax of cooperative matrices of slang 2025.7-2025.8, i.e. for Vulkan SDK 1.4.313 only; newer versions of `slangc` do not compile it. Cooperative vectors have the same syntax in all versions. Test 095 (variant `slang_cm_old`, skipped by default) |
| `-litenn_coopvec 0` | `1` | LiteNN (Slang back end): a local `float` array of a kernel or a function which is used only as input/output of `LiteNN::LinearForward`/`LinearForward_ReLU` and as data of `LiteNN::ReLU`/`LeakyReLU` (size of the call <= size of the array), for reading elements `a[i]` and as an argument of functions whose parameters follow the same rules is declared as `CoopVec<half, N>` (such parameters too): activations stay in registers between layers. Its values are always representable in fp16, so the result does not change. kslicer prints a line `[LiteNN]: ...` for every such candidate, with the reason if it stays an array. `0` keeps all arrays as arrays (for comparison or as a workaround). Test 112 (variants `slang`, `slang_nocv`) |
| `-mt_shader_compile 0` | `1` | Generate a sequential shader build script instead of the parallel one (Linux; Windows `.bat` scripts are always sequential) |
| `-skip_shader_includes 0` | `1` | Add `-I..` and include folders to the `slangc` command lines (usually not needed) |
| `-auxshadercc "<flags>"` | | Extra flags for the shader compiler in the build script |
| `-spirv_ver <ver>` (alias `-cc`) | compiler default | Target SPIR-V version, e.g. `13` for SPIR-V 1.3 |
| `-vulkan_ver <ver>` | `12` | Target Vulkan version; `11` limits SPIR-V to 1.3 |

### Kernels and execution

| Option | Default | Meaning |
|--------|---------|---------|
| `-reorderLoops YX` | `XY` | For 2D IPV kernels written with `y` outer and `x` inner: makes `x` the fastest GPU thread index. **Always use it for images**: memory-bound kernels become several times faster |
| `-megakernel 1` | `0` | Each RTV control function becomes one shader instead of a sequence of kernels |
| `-persistent 1` | `0` | Persistent rays for RTV megakernels (`-megakernel 1`): all threads of a subgroup trace the same pixel, see [concepts.md](concepts.md#execution-strategies-from-one-source) |
| `-enableSubgroup 0\|1` | not set | Allow subgroup operations (reductions, hash tables). If not set, only optimizations that are always correct are used where the device supports them |
| `-warpSize <n>` | `32` | Subgroup size assumed by reductions to skip synchronization |
| `-atomicf_emul 1` | `0` | Emulate float atomics (`InterlockedAdd` on float, `InterlockedAdd3f`, `ReduceAdd<float>`) with a CAS loop on a `uint` view of the buffer, for GPUs without `shaderBufferFloat32AtomicAdd`. Slang only; `2` is the same as `1` |
| `-pattern ipv\|rtv` | | Ignored: the pattern is chosen by the kernel name prefix. Kept for old launch configs |

### Ray tracing

| Option | Default | Meaning |
|--------|---------|---------|
| `-enable_ray_tracing_pipeline 1` | `0` | With `-megakernel 1`: use the Vulkan ray tracing pipeline (raygen and hit shaders) instead of ray queries in compute shaders, if the class uses acceleration structures |
| `-force_ray_tracing_pipeline 1` | `0` | The same, and always request ray tracing features |
| `-enable_callable_shaders 1` | `0` | Use callable shaders in the ray tracing pipeline |
| `-enable_motion_blur 1` | `0` | Motion blur support; implies the ray tracing pipeline |
| `-bothrt 1` | `0` | Wrap the scene member into a proxy that keeps both the user (software) implementation and the Vulkan hardware one, even without custom intersection shaders |

### Data layout and features

| Option | Default | Meaning |
|--------|---------|---------|
| `-const_ubo 1` | `0` | Kernels never write class members: the uniform data buffer is declared read-only in shaders |
| `-uniform_ubo 1` | `0` | Use a Vulkan uniform buffer instead of a storage buffer for class data |
| `-sortubo 1` | `0` | Sort scalar class members in the uniform data structure by size |
| `-halfTex 1` | `0` | Use 16-bit float formats for float textures |
| `-forceEnableHalf`, `-forceEnableInt8`, `-forceEnableInt16`, `-forceEnableInt64` | auto | Force requesting the corresponding shader arithmetic type features |
| `-force8bitStorage`, `-force16bitStorage` | auto | Force requesting 8/16-bit storage features (they are detected automatically from member types) |

### Back end specific

| Option | Default | Meaning |
|--------|---------|---------|
| `-cuda_async 1` | `0` | CUDA: asynchronous code. By default the generated class is simple and synchronous: the default stream, `cudaMemcpy`, no events or pinned memory (it is meant for older CUDA and for HIP); the control function for device pointers is `<Func>GPU(...)`, it copies plain members to the device and back and waits for the result. With `1` the work goes to streams: `<Func>Cmd(stream, ...)` only puts copies and launches into the stream (so it can be captured into a CUDA graph), plain members go through pinned staging, times are measured with events. Hand-written code can check `KSLICER_CUDA_ASYNC` of `kslicer_cuda_rt.h` (tests 002, apps 06, 19). Indirect dispatch uses dynamic parallelism in both variants |
| `-useCUB 0` | `1` | CUDA: do not use CUB for scan and sort |
| `-skip_ubo_read 1` | `0` | CUDA: do not read class data back from the GPU after control functions |
| `-ispc_threads <0\|1\|2>` | `0` | ISPC threading model: `0` ISPC tasks (`launch`, needs `ispc_tasksys.cpp`), `1` single thread, `2` OpenMP loop over blocks, each block is an ISPC call |
| `-ispc_target <target>` | `avx2-i32x8` | ISPC `--target` written to `z_build_ispc.sh`, e.g. `avx512skx-x16` |
| `-ispc_explicit_id 1` | `0` | ISPC: explicit thread indices |
| `-ispc_wave_chunk <N>` | `1024` | ISPC, RTV with `-megakernel 0`: control function is executed for chunks of N threads (rows of 2D threads) by OpenMP threads, payload arrays of a chunk stay in cache |
| `-ispc_mega_chunk <N>` | `256` | ISPC, RTV with `-megakernel 1`: threads in one OpenMP work item of a megakernel |
| `-ispc_process_include 1` | `0` | ISPC: headers of `include/` are rewritten as other code (as for Slang); by default they are written for ISPC and included to kernels as is |
| `-wgpu_ver <n>` | `30` | WebGPU: API version of the generated code |

Options not listed here (`-vec_in_ubo`, `-const_shit`, `-new_rawname`, `-fwdfundecl`,
`-makerInterfaceName`, `-composInterface`, `-composImplementation`, `-temp_suffix`, `-cl-std`)
are internal or used by specific projects.

## Config file (kmake.json)

A config file keeps the translator settings next to the sample and is easier to maintain than a
long command line. Paths in it are relative to the config file. Comments (`//`) are allowed.

```jsonc
{
  "mainClass"     : "MyAlgo",                  // the class to translate (-mainClass)
  "source"        : ["my_algo.cpp"],           // input files, merged in this order
  "baseClasses"   : [],                        // base classes of mainClass, from leaf to root
  "composClasses" : [],                        // composition, see below
  "kernels" : {                                // per-kernel settings
    "kernel2D_Trace" : {"wgSize": [8, 8, 1]}
  },
  "options" : {                                // any command line options, without the input file
    "-shaderCC"     : "slang",
    "-reorderLoops" : "YX",
    "-timestamps"   : "1"
  },
  "defines"        : {"MY_DEFINE": "1"},       // like -DMY_DEFINE=1
  "includeProcess" : [],                       // like -I<dir> process
  "includeIgnore"  : ["../LiteMath"],          // like -I<dir> ignore
  "end" : ""
}
```

Run it as `kslicer apps/my_app/kmake.json`, or from the sample folder as
`../../cmake-build-release/kslicer $PWD/kmake.json -selfdir $PWD/../..`. Options given on the
command line override the ones in `"options"`. A sample may have several configs for different
variants, e.g. `apps/tests/042_atomic_add_float/kmake_hw.json` and `kmake_emul.json`.

### Keys

| Key | Meaning |
|-----|---------|
| `mainClass` | Name of the main class |
| `source` | Array of input `.cpp` files |
| `baseDirectory` | Base folder for relative paths instead of the config folder |
| `baseClasses` | Base classes of the main class whose members and kernels are translated too, listed from leaf to root. Example: `apps/tests/034_inheritance_v1` |
| `composClasses` | Classes that the main class contains by pointer to an interface (composition). See below |
| `kernels` | Per-kernel settings by kernel name: `wgSize` (work group size). Default sizes for all kernels of one dimension: `default1D`, `default2D`, `default3D` |
| `options` | Command line options as `"-name": "value"` |
| `defines` | Preprocessor defines, `{"NAME": "value"}` |
| `includeProcess`, `includeIgnore` | Folders, as `-I<dir> process` and `-I<dir> ignore` |
| `excludedControlFunctions` | Names of public methods that must not be treated as control functions |
| `additionaIncludes` | Extra `#include` lines for the generated header, like `-cpp_include` (the key is spelled this way) |
| `appendGroups` | Groups of member vectors for `CommitAppendedData()`: `{"group": ["m_vec1", "m_vec2"]}`. See below |
| `requireFeatures` | Feature IDs from [features.md](features.md) that the program needs: `["scan", "rt_query_hw"]`. kslicer stops with an error if the selected back end does not support one of them or its status is unknown, and warns about partial and experimental ones. Without this key nothing is checked. If `doc/features.md` is not found, kslicer only warns and continues |
| `appendRewriteGroups` | Names of append groups that `CommitAppendedData()` copies entirely, not only appended elements: `["otherGroup"]`. See below |

Work group sizes: the defaults (256 for 1D kernels, 32×8 for 2D) are good in most cases. Set
`wgSize` for named kernels or with `default1D`/`default2D`/`default3D`. The keys `default` and
`all` apply one size to **every** kernel regardless of its dimension, and they also override
named entries, but only by the keys they contain: with `"all": {"nonConstantData": ...}` a named
`wgSize` is kept. A 2D size under `default` breaks 1D reductions, so do not use it.

### Appending to member vectors: CommitAppendedData()

If the main class declares `virtual void CommitAppendedData() {}` (next to `CommitDeviceData()`), the
generated class tracks `size()` and `capacity()` of the plain member vectors used on GPU and
implements `CommitAppendedData()`:

- Elements appended since the last `CommitDeviceData()` / `CommitAppendedData()` are copied to GPU;
  sizes in class data (UBO) are updated together with all other plain members.
- If data of a vector does not fit its GPU buffer anymore, the whole **group** of this vector is
  re-allocated, copied again, and the bindings of the group vectors are updated in all descriptor
  sets. Like `std::vector`, the new GPU capacity has a reserve: `max(capacity(), oldGpuCapacity*factor)`,
  the factor is `SetAppendGrowFactor(float)` / `GetAppendGrowFactor()` of the generated class (default 2).
- Every group has its own memory allocation. Groups are listed in the config; vectors that are not
  listed form the group `otherGroup`:

```jsonc
"appendGroups" : {
  "geometry"  : ["m_vertPos", "m_indices"],
  "materials" : ["m_materials"]
}
```

Changes of already committed elements are not detected automatically. There are two ways to copy
them without a full `CommitDeviceData()`:
- `InvalidateAppendedData("m_vec", first)` of the generated class marks elements of `m_vec` from
  `first` to the end as changed; the next `CommitAppendedData()` copies them. It returns `false`
  for an unknown or untracked vector name.
- `appendRewriteGroups` lists groups that are small and often rewritten on the host (materials,
  lights, settings): `CommitAppendedData()` copies all vectors of such groups entirely.

```jsonc
"appendGroups"        : {"geometry" : ["m_vertPos", "m_indices"]},
"appendRewriteGroups" : ["otherGroup"]   // all vectors which are not listed in "appendGroups"
```

The generated `Update_m_vec(first, size)` functions, which copy a range of a vector immediately, also
work for tracked vectors: if the range does not fit the current GPU buffer, it is only marked as
changed and copied by the next `CommitAppendedData()`.

Notes:
- Other changes of committed elements need `CommitDeviceData()`.
- Hash maps, vectors of objects with virtual functions and vectors accessed via buffer reference
  are not tracked (the translator prints a warning): call `CommitDeviceData()` after changing them.
- When you record command buffers yourself (`...Cmd` functions), re-record them after
  `CommitAppendedData()`. After a full `CommitDeviceData()` call `SetVulkanInOutFor_...()` again.
- `GetAppendGroupReallocCount("group")` and `GetAppendGpuCapacity("m_vec")` of the generated class
  show what happened. Example and test: `apps/tests/064_commit_appended`.

#### Adding geometry to a ray tracing scene

`CommitAppendedData()` also handles new meshes and instances added to an `ISceneObject` after the
first commit (`AddGeom_Triangles3f`, `AddInstance`, `CommitScene`), for both kinds of ray tracing:
- Hardware ray tracing (`-bothrt 1` or RTX): BLAS and TLAS are built on the host side by `VulkanRTX`;
  `CommitAppendedData()` updates the acceleration structure bindings in all descriptor sets, because
  TLAS may be re-created when it grows.
- Software ray tracing (`composClasses` with `BVH2CommonRT`): BVH vectors of the implementation are
  prefixed members of the generated class (`m_pAccelStruct_m_allNodes`, ...). List them in an append
  group and mark the rewritten TLAS range with `InvalidateAppendedData`, for example from the update
  hook `m_pAccelStruct->m_pUpdate_m_allNodes` of `BVH2CommonRT`:

```jsonc
"appendGroups" : {
  "bvh" : ["m_pAccelStruct_m_allNodes", "m_pAccelStruct_m_vertPos", "m_pAccelStruct_m_indices",
           "m_pAccelStruct_m_primIndices", "m_pAccelStruct_m_geomOffsets", "m_pAccelStruct_m_bvhOffsets"]
},
"appendRewriteGroups" : ["otherGroup"]  // instance matrices, geometry ids by instance, ...
```

Test with both variants (`kmake_sw.json`, `kmake_hw.json`): `apps/tests/065_scene_append`.

### Composition and custom intersection

`composClasses` describes a member of the main class that holds an interface implemented by
another class, typically the ray tracing scene. Only one composition is currently supported.

```jsonc
"composClasses" : [{
  "interface"      : "ISceneObject",          // interface type of the member
  "implementation" : "BFRayTrace",            // class that implements it and is translated too
  "intersection"   : {                        // optional: custom primitive intersection
    "shader" : "IntersectionShader",          //   intersection function of the implementation
    "accel"  : "m_pRayTraceImpl"              //   member that holds the acceleration structure
  }
}]
```

The intersection function is used both in hardware ray tracing (as an intersection shader) and in
software BVH traversal. Examples: `apps/tests/035_intersection_shader`,
`apps/tests/046_intersection_shader_v2` (`kmake_rq.json` for ray queries, `kmake_cs.json` for
compute shaders).
