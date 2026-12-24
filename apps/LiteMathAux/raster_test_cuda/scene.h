#pragma once
// common part of the C++ reference (main.cpp) and of the GPU rasterizer (gpu.cu) of raster_test_cuda
#include <cstdint>
#include <vector>
#include "LiteMath.h"

namespace rtest // own namespace: float2/float4 of the global namespace are CUDA types in .cu files
{
using LiteMath::float2;
using LiteMath::float4;

struct TestVaryings
{
  float4 color;
  float2 uv;
};

struct TestFlat
{
  uint32_t tri;
  uint32_t corner0;
};

struct TestOut
{
  float4          color; ///< target 0, RGBA32F
  LiteMath::uint4 id;    ///< target 1, RGBA32_UINT: triangle, bits of interpolated uv, flat data
  float4          color8;///< target 2, RGBA8
};

/// one draw of a scenario: triangles [first, first + count) of the vertex arrays and the state of LiteRS::Pipeline
struct TestDraw
{
  uint32_t first;
  uint32_t count;
  uint32_t cullMode;      ///< LiteRS::CullMode
  uint32_t frontFace;
  uint32_t polygonMode;
  uint32_t depthTest;
  uint32_t depthWrite;
  uint32_t depthCompare;
  uint32_t blendMode;
  float    viewport[6];   ///< x, y, width, height, minDepth, maxDepth
  bool     depthOnly;     ///< no pixel shader
};

struct TestScene
{
  int                   width  = 0;
  int                   height = 0;
  std::vector<float4>   pos;    ///< clip space positions, 3 for every triangle
  std::vector<float4>   color;
  std::vector<TestDraw> draws;
  float4                clearColor = float4(0.1f, 0.2f, 0.3f, 0.4f);
  float                 clearDepth = 1.0f;
};

/// images of a scenario
struct TestImages
{
  std::vector<float4>          color;
  std::vector<LiteMath::uint4> id;
  std::vector<uint32_t>        color8;
  std::vector<float>           depth;
};

/// renders the scene on GPU (gpu.cu)
void RenderGPU(const TestScene& a_scene, TestImages& a_out);
}
