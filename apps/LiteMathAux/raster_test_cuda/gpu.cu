// GPU side of raster_test_cuda: the scenes of main.cpp drawn by kslicer_cuda_raster.h
#include "scene.h"
#include "kslicer_cuda_raster.h"
#include <cstdio>

namespace rtest
{
using kslicer_rs::Vertex;

/// shaders of the test, the same as RefShaders of main.cpp
struct TestDrawGPU
{
  typedef kslicer_rs::WithFlat<TestVaryings, TestFlat> W;
  static constexpr int  INTERP_WORDS = int(sizeof(TestVaryings)/sizeof(float));
  static constexpr bool HAS_PS       = true;
  typedef TestOut PSOut;

  const float4* pos;
  const float4* color;
  uint32_t      first;

  __device__ Vertex<W> VS(uint32_t a_triId, uint32_t a_corner) const
  {
    const uint32_t v = first + a_triId*3 + a_corner;
    Vertex<W> res;
    res.pos            = pos[v];
    res.attr.attr.color = color[v];
    res.attr.attr.uv    = float2(pos[v].x, pos[v].y);
    res.attr.flat.tri     = v/3;
    res.attr.flat.corner0 = v;
    return res;
  }

  __device__ TestOut PS(const W& a_in) const
  {
    TestOut res;
    res.color  = a_in.attr.color;
    res.id     = LiteMath::uint4(a_in.flat.tri, __float_as_uint(a_in.attr.uv.x), __float_as_uint(a_in.attr.uv.y), a_in.flat.corner0);
    res.color8 = a_in.attr.color;
    return res;
  }
};

struct NoVaryingsGPU { float unused; };

struct TestDepthDrawGPU
{
  typedef NoVaryingsGPU W;
  static constexpr int  INTERP_WORDS = 1;
  static constexpr bool HAS_PS       = false;
  typedef float4 PSOut;

  const float4* pos;
  uint32_t      first;

  __device__ Vertex<W> VS(uint32_t a_triId, uint32_t a_corner) const
  {
    Vertex<W> res;
    res.pos         = pos[first + a_triId*3 + a_corner];
    res.attr.unused = 0.0f;
    return res;
  }
  __device__ float4 PS(const W&) const { return float4(0.0f); }
};

/// linear device images
struct TestTargets
{
  __host__ __device__ static constexpr uint32_t Format(int i) { return i == 0 ? kslicer_rs::TGT_RGBA32F : (i == 1 ? kslicer_rs::TGT_RGBA32UI : (i == 2 ? kslicer_rs::TGT_RGBA8 : kslicer_rs::TGT_NONE)); }
  static constexpr bool HAS_DEPTH = true;

  float4*          color;
  LiteMath::uint4* id;
  uint32_t*        color8;
  float*           depth;
  int              width;

  __device__ float LoadDepth(int x, int y) const              { return depth[y*width + x]; }
  __device__ void  StoreDepth(int x, int y, float a_v) const  { depth[y*width + x] = a_v; }
  __device__ float4 LoadF(int, int x, int y) const            { return color[y*width + x]; }
  __device__ void   StoreF(int, int x, int y, float4 a_v) const { color[y*width + x] = a_v; }
  __device__ uint32_t LoadU(int, int x, int y) const            { return color8[y*width + x]; }
  __device__ void     StoreU(int, int x, int y, uint32_t a_v) const { color8[y*width + x] = a_v; }
  __device__ LiteMath::uint4 LoadU4(int, int x, int y) const    { return id[y*width + x]; }
  __device__ void StoreU4(int, int x, int y, LiteMath::uint4 a_v) const { id[y*width + x] = a_v; }
};

/// Pipeline-like struct for kslicer_rs::MakeState
struct TestPipe
{
  struct { float x, y, width, height, minDepth, maxDepth; } viewport;
  uint32_t cullMode, frontFace, polygonMode, depthCompare, blendMode;
  bool depthTest, depthWrite;
  const float* depth;
};

template<typename T>
static T* Alloc(size_t a_count) { T* p = nullptr; kslicer_rs::Check(cudaMalloc(&p, a_count*sizeof(T)), "malloc"); return p; }

void RenderGPU(const TestScene& a_scene, TestImages& a_out)
{
  const size_t pixels = size_t(a_scene.width)*size_t(a_scene.height);
  float4*          pos    = Alloc<float4>(a_scene.pos.size());
  float4*          color  = Alloc<float4>(a_scene.color.size());
  TestTargets      tgt;
  tgt.color  = Alloc<float4>(pixels);
  tgt.id     = Alloc<LiteMath::uint4>(pixels);
  tgt.color8 = Alloc<uint32_t>(pixels);
  tgt.depth  = Alloc<float>(pixels);
  tgt.width  = a_scene.width;
  cudaMemcpy(pos,   a_scene.pos.data(),   a_scene.pos.size()*sizeof(float4),   cudaMemcpyHostToDevice);
  cudaMemcpy(color, a_scene.color.data(), a_scene.color.size()*sizeof(float4), cudaMemcpyHostToDevice);

  kslicer_rs::Buffers buffers;
  kslicer_rs::Clear(tgt, a_scene.width, a_scene.height, a_scene.clearColor, LiteMath::uint4(7u), a_scene.clearDepth, 0);
  for(const auto& d : a_scene.draws)
  {
    TestPipe pipe;
    pipe.viewport = {d.viewport[0], d.viewport[1], d.viewport[2], d.viewport[3], d.viewport[4], d.viewport[5]};
    pipe.cullMode = d.cullMode; pipe.frontFace = d.frontFace; pipe.polygonMode = d.polygonMode;
    pipe.depthCompare = d.depthCompare; pipe.blendMode = d.blendMode;
    pipe.depthTest = d.depthTest != 0; pipe.depthWrite = d.depthWrite != 0; pipe.depth = tgt.depth;
    const kslicer_rs::State st = kslicer_rs::MakeState(pipe, a_scene.width, a_scene.height);
    if(d.depthOnly)
    {
      TestDepthDrawGPU draw;
      draw.pos = pos; draw.first = d.first*3;
      kslicer_rs::DrawTriangles(buffers, draw, tgt, st, d.count, 0);
    }
    else
    {
      TestDrawGPU draw;
      draw.pos = pos; draw.color = color; draw.first = d.first*3;
      kslicer_rs::DrawTriangles(buffers, draw, tgt, st, d.count, 0);
    }
  }
  kslicer_rs::Check(cudaDeviceSynchronize(), "sync");

  a_out.color.resize(pixels); a_out.id.resize(pixels); a_out.color8.resize(pixels); a_out.depth.resize(pixels);
  cudaMemcpy(a_out.color.data(),  tgt.color,  pixels*sizeof(float4),          cudaMemcpyDeviceToHost);
  cudaMemcpy(a_out.id.data(),     tgt.id,     pixels*sizeof(LiteMath::uint4), cudaMemcpyDeviceToHost);
  cudaMemcpy(a_out.color8.data(), tgt.color8, pixels*sizeof(uint32_t),        cudaMemcpyDeviceToHost);
  cudaMemcpy(a_out.depth.data(),  tgt.depth,  pixels*sizeof(float),           cudaMemcpyDeviceToHost);
  cudaFree(pos); cudaFree(color); cudaFree(tgt.color); cudaFree(tgt.id); cudaFree(tgt.color8); cudaFree(tgt.depth);
}
}
