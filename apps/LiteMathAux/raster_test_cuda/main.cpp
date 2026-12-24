// raster_test_cuda: the GPU rasterizer of the CUDA back end (templates_cuda/kslicer_cuda_raster.h) against the C++
// reference LiteRS (raster.h) on random scenes: all targets and depth must be equal bit by bit.
// usage: raster_test_cuda [--seed N] [--scenes N] [--big] [--overlap] [--repeat N]
// --overlap: many overlapping triangles with blending and without depth test (the result depends on the order of
// triangles in every pixel); --repeat N: renders every scene N times on GPU, every image must be equal to the reference
#include "scene.h"
#include "raster.h"
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <chrono>

using namespace rtest;

/// shaders of the C++ reference, the same as TestDrawGPU of gpu.cu
class RefShaders
{
public:
  const TestScene* scene = nullptr;

  float4 VS(uint32_t a_vertId, uint32_t a_first, TestVaryings* a_out, TestFlat* a_flat) const
  {
    const uint32_t v = a_first + a_vertId;
    a_out->color   = scene->color[v];
    a_out->uv      = float2(scene->pos[v].x, scene->pos[v].y);
    a_flat->tri     = v/3;
    a_flat->corner0 = v;
    return scene->pos[v];
  }

  TestOut PS(const TestVaryings& a_in, const TestFlat& a_flat) const
  {
    TestOut res;
    uint32_t ux, uy;
    std::memcpy(&ux, &a_in.uv.x, 4);
    std::memcpy(&uy, &a_in.uv.y, 4);
    res.color  = a_in.color;
    res.id     = LiteMath::uint4(a_flat.tri, ux, uy, a_flat.corner0);
    res.color8 = a_in.color;
    return res;
  }

  float4 VSDepth(uint32_t a_vertId, uint32_t a_first) const { return scene->pos[a_first + a_vertId]; }
};

static void RenderCPU(const TestScene& a_scene, TestImages& a_out)
{
  LiteImage::Image2D<float4>          color(a_scene.width, a_scene.height);
  LiteImage::Image2D<LiteMath::uint4> id(a_scene.width, a_scene.height);
  LiteImage::Image2D<uint32_t>        color8(a_scene.width, a_scene.height);
  LiteImage::Image2D<float>           depth(a_scene.width, a_scene.height);
  LiteRS::Pipeline pipe;
  pipe.SetColorTarget(color, 0);
  pipe.SetColorTarget(id, 1);
  pipe.SetColorTarget(color8, 2);
  pipe.SetDepthTarget(depth);
  pipe.cpu.multithreaded = false; // lines are clipped by the scissor (as on GPU), not by bins
  pipe.clearColor     = a_scene.clearColor;
  pipe.clearUintColor = LiteMath::uint4(7u);
  pipe.clearDepth     = a_scene.clearDepth;
  LiteRS::Clear(pipe);

  RefShaders sh;
  sh.scene = &a_scene;
  for(const auto& d : a_scene.draws)
  {
    pipe.viewport.x = d.viewport[0]; pipe.viewport.y = d.viewport[1]; pipe.viewport.width = d.viewport[2]; pipe.viewport.height = d.viewport[3];
    pipe.viewport.minDepth = d.viewport[4]; pipe.viewport.maxDepth = d.viewport[5];
    pipe.cullMode     = LiteRS::CullMode(d.cullMode);
    pipe.frontFace    = LiteRS::FrontFace(d.frontFace);
    pipe.polygonMode  = LiteRS::PolygonMode(d.polygonMode);
    pipe.depthTest    = d.depthTest != 0;
    pipe.depthWrite   = d.depthWrite != 0;
    pipe.depthCompare = LiteRS::CompareOp(d.depthCompare);
    pipe.blendMode    = LiteRS::BlendMode(d.blendMode);
    if(d.depthOnly)
      LiteRS::DrawTriangles(pipe, &sh, &RefShaders::VSDepth, d.count*3, d.first*3);
    else
      LiteRS::DrawTriangles(pipe, &sh, &RefShaders::VS, &RefShaders::PS, d.count*3, d.first*3);
  }
  a_out.color.assign(color.data(),   color.data()  + color.vector().size());
  a_out.id.assign(id.data(),         id.data()     + id.vector().size());
  a_out.color8.assign(color8.data(), color8.data() + color8.vector().size());
  a_out.depth.assign(depth.data(),   depth.data()  + depth.vector().size());
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

struct Gen
{
  std::mt19937 rnd;
  float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rnd); }
  int   I(int a, int b)     { return std::uniform_int_distribution<int>(a, b)(rnd); }
};

/// a triangle in clip space; kind: 0 - small, 1 - medium, 2 - large, 3 - crosses near/far, 4 - outside of the guard band,
/// 5 - vertices on pixel/tile borders, 6 - degenerate
static void AddTriangle(Gen& g, TestScene& s, int a_kind)
{
  const float cx = g.U(-1.1f, 1.1f), cy = g.U(-1.1f, 1.1f);
  const float size = (a_kind == 0) ? g.U(0.001f, 0.03f) : (a_kind == 1 ? g.U(0.03f, 0.3f) : g.U(0.5f, 2.5f));
  for(int k = 0; k < 3; k++)
  {
    float4 p;
    const float w = g.U(0.5f, 4.0f);
    p.x = (cx + g.U(-size, size))*w;
    p.y = (cy + g.U(-size, size))*w;
    p.z = g.U(0.0f, 1.0f)*w;
    p.w = w;
    if(a_kind == 3)
      p.z = g.U(-0.7f, 1.7f)*w;
    if(a_kind == 4)
    {
      p.x = g.U(-150.0f, 150.0f)*w;
      p.y = g.U(-150.0f, 150.0f)*w;
    }
    if(a_kind == 5) // vertices on tile borders, on pixel centers (edges through pixel centers: top-left rule), +-1 sub-pixel
    {
      const float half = (g.I(0, 1) == 0) ? 0.5f : 0.0f;
      const float sx = float(16*g.I(0, s.width/16)  + g.I(-3, 3)) + half + float(g.I(-1, 1))/256.0f*float(g.I(0, 1));
      const float sy = float(16*g.I(0, s.height/16) + g.I(-3, 3)) + half + float(g.I(-1, 1))/256.0f*float(g.I(0, 1));
      p.x = (sx/float(s.width)*2.0f - 1.0f)*w;
      p.y = (sy/float(s.height)*2.0f - 1.0f)*w;
    }
    if(a_kind == 6 && k == 2)
      p = s.pos[s.pos.size() - 1]*1.0f + (s.pos[s.pos.size() - 1] - s.pos[s.pos.size() - 2])*0.5f;
    s.pos.push_back(p);
    s.color.push_back(float4(g.U(0.0f, 1.0f), g.U(0.0f, 1.0f), g.U(0.0f, 1.0f), g.U(0.0f, 1.0f)));
  }
}

/// 1-3 draws of 100k-1M medium and large triangles over a small image, blending ALPHA or ADD, no depth test
static TestScene MakeOverlapScene(Gen& g)
{
  TestScene s;
  s.width  = g.I(16, 256);
  s.height = g.I(16, 256);
  const int draws = g.I(1, 3);
  for(int d = 0; d < draws; d++)
  {
    TestDraw draw = {};
    draw.first = uint32_t(s.pos.size()/3);
    draw.count = uint32_t(g.I(100000, 1000000));
    for(uint32_t t = 0; t < draw.count; t++)
      AddTriangle(g, s, g.I(0, 3) == 0 ? 2 : 1);
    draw.cullMode     = 0;
    draw.blendMode    = uint32_t(g.I(1, 2));
    draw.depthOnly    = false;
    draw.viewport[0] = 0.0f; draw.viewport[1] = 0.0f; draw.viewport[2] = float(s.width); draw.viewport[3] = float(s.height);
    draw.viewport[4] = 0.0f; draw.viewport[5] = 1.0f;
    s.draws.push_back(draw);
  }
  return s;
}

static TestScene MakeScene(uint32_t a_seed, bool a_big, bool a_overlap)
{
  Gen g;
  g.rnd.seed(a_seed);
  if(a_overlap)
    return MakeOverlapScene(g);
  TestScene s;
  s.width  = g.I(1, 4) == 1 ? g.I(1, 40) : g.I(100, 700);
  s.height = g.I(1, 4) == 1 ? g.I(1, 40) : g.I(100, 500);
  const int draws = g.I(1, 5);
  for(int d = 0; d < draws; d++)
  {
    TestDraw draw;
    draw.first = uint32_t(s.pos.size()/3);
    draw.count = a_big ? uint32_t(g.I(200000, 600000)) : uint32_t(g.I(1, 3) == 1 ? g.I(1, 10) : g.I(10, 3000));
    for(uint32_t t = 0; t < draw.count; t++)
    {
      const int r = g.I(0, 99);
      AddTriangle(g, s, r < 45 ? 0 : (r < 75 ? 1 : (r < 82 ? 2 : (r < 90 ? 3 : (r < 94 ? 4 : (r < 98 ? 5 : 6))))));
    }
    draw.cullMode     = uint32_t(g.I(0, 2));
    draw.frontFace    = uint32_t(g.I(0, 1));
    draw.polygonMode  = (g.I(0, 5) == 0) ? uint32_t(g.I(1, 2)) : 0u;
    draw.depthTest    = uint32_t(g.I(0, 3) != 0);
    draw.depthWrite   = uint32_t(g.I(0, 3) != 0);
    draw.depthCompare = uint32_t(g.I(0, 3) == 0 ? g.I(0, 7) : 1);
    draw.blendMode    = uint32_t(g.I(0, 2));
    draw.depthOnly    = (g.I(0, 7) == 0);
    if(g.I(0, 3) == 0) // viewport smaller than the image (scissor) or out of it
    {
      draw.viewport[0] = g.U(-50.0f, float(s.width)*0.5f);
      draw.viewport[1] = g.U(-50.0f, float(s.height)*0.5f);
      draw.viewport[2] = g.U(1.0f, float(s.width));
      draw.viewport[3] = g.U(1.0f, float(s.height));
    }
    else
    {
      draw.viewport[0] = 0.0f; draw.viewport[1] = 0.0f; draw.viewport[2] = float(s.width); draw.viewport[3] = float(s.height);
    }
    draw.viewport[4] = 0.0f;
    draw.viewport[5] = (g.I(0, 3) == 0) ? g.U(0.2f, 1.0f) : 1.0f;
    s.draws.push_back(draw);
    if(g.I(0, 3) == 0) // the same triangles again with depth test EQUAL: depth must be exactly the same
    {
      TestDraw again = draw;
      again.depthCompare = 2; // EQUAL
      again.depthTest    = 1;
      again.depthOnly    = false;
      again.polygonMode  = 0;
      s.draws.push_back(again);
    }
  }
  return s;
}

template<typename T>
static size_t CountDiff(const std::vector<T>& a, const std::vector<T>& b, int a_width, int& a_firstX, int& a_firstY)
{
  size_t n = 0;
  a_firstX = a_firstY = -1;
  for(size_t i = 0; i < a.size(); i++)
    if(std::memcmp(&a[i], &b[i], sizeof(T)) != 0)
    {
      if(n == 0) { a_firstX = int(i % size_t(a_width)); a_firstY = int(i / size_t(a_width)); }
      n++;
    }
  return n;
}

int main(int argc, const char** argv)
{
  uint32_t seed = 1, scenes = 200;
  uint32_t repeat = 1;
  bool big = false, overlap = false;
  for(int i = 1; i < argc; i++)
  {
    const std::string a = argv[i];
    if(a == "--seed" && i + 1 < argc)   seed   = uint32_t(std::stoul(argv[++i]));
    if(a == "--scenes" && i + 1 < argc) scenes = uint32_t(std::stoul(argv[++i]));
    if(a == "--big")                    big    = true;
    if(a == "--overlap")                overlap = true;
    if(a == "--repeat" && i + 1 < argc) repeat = uint32_t(std::stoul(argv[++i]));
  }

  int failed = 0;
  double msCPU = 0.0, msGPU = 0.0;
  for(uint32_t sc = 0; sc < scenes; sc++)
  {
    const TestScene scene = MakeScene(seed + sc, big, overlap);
    TestImages ref;
    auto t0 = std::chrono::high_resolution_clock::now();
    RenderCPU(scene, ref);
    auto t1 = std::chrono::high_resolution_clock::now();
    msCPU += std::chrono::duration<double, std::milli>(t1 - t0).count();
    for(uint32_t run = 0; run < repeat; run++)
    {
      TestImages gpu;
      auto t2 = std::chrono::high_resolution_clock::now();
      RenderGPU(scene, gpu);
      auto t3 = std::chrono::high_resolution_clock::now();
      msGPU += std::chrono::duration<double, std::milli>(t3 - t2).count();

      int x[4], y[4];
      const size_t dc = CountDiff(ref.color,  gpu.color,  scene.width, x[0], y[0]);
      const size_t di = CountDiff(ref.id,     gpu.id,     scene.width, x[1], y[1]);
      const size_t d8 = CountDiff(ref.color8, gpu.color8, scene.width, x[2], y[2]);
      const size_t dz = CountDiff(ref.depth,  gpu.depth,  scene.width, x[3], y[3]);
      size_t tris = 0;
      for(const auto& d : scene.draws)
        tris += d.count;
      if(dc + di + d8 + dz != 0)
      {
        failed++;
        std::printf("scene %u (seed %u, run %u, %dx%d, %zu draws, %zu triangles): different pixels color %zu, id %zu, rgba8 %zu, depth %zu; first at (%d,%d) (%d,%d) (%d,%d) (%d,%d)\n",
                    sc, seed + sc, run, scene.width, scene.height, scene.draws.size(), tris, dc, di, d8, dz, x[0], y[0], x[1], y[1], x[2], y[2], x[3], y[3]);
        if(di != 0)
        {
          const size_t i = size_t(y[1])*size_t(scene.width) + size_t(x[1]);
          std::printf("  id at (%d,%d): cpu (%u %08x %08x %u), gpu (%u %08x %08x %u)\n", x[1], y[1], ref.id[i].x, ref.id[i].y, ref.id[i].z, ref.id[i].w,
                      gpu.id[i].x, gpu.id[i].y, gpu.id[i].z, gpu.id[i].w);
        }
      }
    }
  }
  std::printf("%u scenes x %u runs, %d failed; time: C++ %.1f ms, GPU %.1f ms (including copies)\n", scenes, repeat, failed, msCPU, msGPU);
  return failed == 0 ? 0 : 1;
}
