#pragma once
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// kslicer_cuda_raster.h: software rasterizer of the CUDA back end of kernel_slicer for LiteRS draws (graphics pipeline).
//
// The math is a port of the C++ reference apps/LiteMath/raster.h (LiteRS::detail): the same fixed point setup (8 bits
// of sub-pixel precision, int64 edge functions, top-left rule), clipping by near, far and guard band planes, culling,
// depth test, perspective correct interpolation, blending, DDA lines and points. Floating point operations of the
// rasterizer are written with intrinsics which round to nearest (__fmul_rn, __fadd_rn, __fdiv_rn, __dmul_rn, ...): nvcc
// does not contract them into FMA and --use_fast_math does not approximate them, so the coverage, depth and
// interpolated varyings are equal to the C++ reference bit by bit for the same output of the vertex shader.
// Keep it in sync with raster.h; apps/LiteMathAux/raster_test_cuda compares them.
//
// One draw is a sequence of kernels (sort-middle, as Laine and Karras 2011, with one level of binning):
//   1. SetupKernel:      a thread per input triangle: vertex shader for 3 corners, trivial reject, clipping, culling,
//                        setup; the first triangle goes to slot 'triId', triangles of clipping to the spill buffer;
//   2. CountPairsKernel, exclusive sum, WritePairsKernel: (tile, triangle) pairs of tiles of TILE_SIZE x TILE_SIZE pixels
//                        which a triangle may cover, in the order of primitives;
//   3. stable radix sort of pairs by tile, TileRangesKernel: triangles of every tile in the order of primitives;
//   4. RasterKernel:     a block per tile, a thread per pixel: all triangles of the tile in order, depth test,
//                        pixel shader, blending; a pixel belongs to one thread, so the result does not depend on scheduling.
// Large draws are split into batches of input triangles which are processed one after another.
//
// The generated code gives two classes as template parameters:
//   Draw (shaders of one draw):
//     typedef ... W;                              // varyings of a vertex: V or WithFlat<V, F>
//     static constexpr int  INTERP_WORDS = ...;   // number of the first 4-byte words of W which are interpolated
//     static constexpr bool HAS_PS = ...;         // false for depth only draws
//     typedef ... PSOut;                          // float4, uint4 or a struct of them (one for each color target)
//     __device__ Vertex<W> VS(uint32_t a_triId, uint32_t a_corner) const; // vertex 'a_corner' (0..2) of input triangle 'a_triId'
//     __device__ PSOut     PS(const W& a_in) const;
//   Tgt (render targets):
//     __host__ __device__ static constexpr uint32_t Format(int i); // TGT_NONE, TGT_RGBA32F, TGT_RGBA8, TGT_RGBA32UI of color target i
//     static constexpr bool HAS_DEPTH = ...;
//     __device__ float LoadDepth(int x, int y) const;  __device__ void StoreDepth(int x, int y, float a_val) const;
//     __device__ LiteMath::float4 LoadF(int i, int x, int y) const; __device__ void StoreF(int i, int x, int y, LiteMath::float4) const;
//     __device__ uint32_t LoadU(int i, int x, int y) const;         __device__ void StoreU(int i, int x, int y, uint32_t) const;
//     __device__ LiteMath::uint4 LoadU4(int i, int x, int y) const; __device__ void StoreU4(int i, int x, int y, LiteMath::uint4) const;
// LiteMath.h (LiteMathCU.h with CUDA_MATH) must be included before this header. The host compiler sees only the types and
// MakeState (the host class of the generated code computes the state of a draw), the rest is compiled by nvcc.
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <algorithm>
#include <stdexcept>

// The device part is compiled by nvcc/hipcc, but not in the OptiX programs (<name>_optix.cu includes the kernels header
// for the types only, and CUB does not compile to OptiX IR).
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(KSLICER_OPTIX_PROGRAMS)
  #define KSLICER_RS_DEVICE
#endif

#if defined(KSLICER_RS_DEVICE) && defined(__HIPCC__)
  #include <hip/hip_runtime.h>
  #include <hipcub/hipcub.hpp>
  namespace kslicer_rs_cub = hipcub;
  #define KSLICER_RS_API(name) hip##name
#elif defined(KSLICER_RS_DEVICE)
  #include <cuda_runtime.h>
  #include <cub/cub.cuh>
  namespace kslicer_rs_cub = cub;
  #define KSLICER_RS_API(name) cuda##name
#endif

namespace kslicer_rs
{
  using LiteMath::float4;
  using LiteMath::uint4;

  constexpr int   SUBPIXEL_BITS     = 8;
  constexpr int   SUBPIXEL_ONE      = 1 << SUBPIXEL_BITS;
  constexpr float GUARD_BAND        = 64.0f;
  constexpr int   TILE_SHIFT        = 4;
  constexpr int   TILE_SIZE         = 1 << TILE_SHIFT;   ///< a block of the raster kernel processes TILE_SIZE x TILE_SIZE pixels
  constexpr int   MAX_COLOR_TARGETS = 4;

  // values of LiteRS enums (as Vulkan)
  enum : uint32_t { CULL_NONE = 0, CULL_FRONT = 1, CULL_BACK = 2 };
  enum : uint32_t { FRONT_CCW = 0, FRONT_CW = 1 };
  enum : uint32_t { POLY_FILL = 0, POLY_LINE = 1, POLY_POINT = 2 };
  enum : uint32_t { CMP_NEVER = 0, CMP_LESS = 1, CMP_EQUAL = 2, CMP_LESS_OR_EQUAL = 3, CMP_GREATER = 4, CMP_NOT_EQUAL = 5,
                    CMP_GREATER_OR_EQUAL = 6, CMP_ALWAYS = 7 };
  enum : uint32_t { BLEND_NONE = 0, BLEND_ALPHA = 1, BLEND_ADD = 2 };
  enum : uint32_t { TGT_NONE = 0, TGT_RGBA32F = 1, TGT_RGBA8 = 2, TGT_RGBA32UI = 3 };

  struct Rect { int x0, y0, x1, y1; };   ///< [x0, x1) x [y0, y1)

  /// state of one draw, LiteRS::detail::Target without images
  struct State
  {
    int      width  = 0;
    int      height = 0;
    Rect     scissor;
    float    vpScale[3];
    float    vpOffset[3];
    uint32_t cullMode;
    uint32_t frontFace;
    uint32_t polygonMode;
    uint32_t depthTest;
    uint32_t depthWrite;
    uint32_t depthCompare;
    uint32_t blendMode;
  };

  template<typename W>
  struct Vertex
  {
    float4 pos;
    W      attr;
  };

  /// varyings of draws without them (depth only draws)
  struct NoVaryings
  {
    uint32_t unused;
  };

  /// varyings with not interpolated data, the same layout as LiteRS::detail::WithFlat
  template<typename V, typename F>
  struct WithFlat
  {
    V attr;
    F flat;
  };

  /// triangle after clipping, viewport transform and setup, see LiteRS::detail::Triangle
  template<typename W>
  struct Triangle
  {
    int64_t A[3], B[3], C[3];
    int64_t bias[3];
    int64_t X[3], Y[3];
    float   invArea;
    float   z[3];
    float   invW[3];
    Rect    bbox;      ///< empty (x0 >= x1) if the triangle is culled
    W       attr[3];
  };

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  // host: state of a draw from LiteRS::Pipeline (a template, so that this header does not depend on raster.h)
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  static inline Rect Intersect(const Rect& a, const Rect& b)
  {
    return Rect{ a.x0 > b.x0 ? a.x0 : b.x0, a.y0 > b.y0 ? a.y0 : b.y0, a.x1 < b.x1 ? a.x1 : b.x1, a.y1 < b.y1 ? a.y1 : b.y1 };
  }

  /// the same as LiteRS::detail::MakeTarget; a_width, a_height: size of the render targets
  template<typename Pipeline>
  static inline State MakeState(const Pipeline& a_pipe, int a_width, int a_height)
  {
    State t;
    t.width  = a_width;
    t.height = a_height;
    const auto& vp = a_pipe.viewport;
    t.vpScale[0]  = 0.5f*vp.width;
    t.vpScale[1]  = 0.5f*vp.height;
    t.vpScale[2]  = vp.maxDepth - vp.minDepth;
    t.vpOffset[0] = vp.x + 0.5f*vp.width;
    t.vpOffset[1] = vp.y + 0.5f*vp.height;
    t.vpOffset[2] = vp.minDepth;
    const Rect vpRect = Rect{ int(std::floor(vp.x)), int(std::floor(vp.y)), int(std::ceil(vp.x + vp.width)), int(std::ceil(vp.y + vp.height)) };
    t.scissor      = Intersect(vpRect, Rect{0, 0, a_width, a_height});
    t.cullMode     = uint32_t(a_pipe.cullMode);
    t.frontFace    = uint32_t(a_pipe.frontFace);
    t.polygonMode  = uint32_t(a_pipe.polygonMode);
    t.depthTest    = (a_pipe.depthTest && a_pipe.depth != nullptr) ? 1u : 0u;
    t.depthWrite   = a_pipe.depthWrite ? 1u : 0u;
    t.depthCompare = uint32_t(a_pipe.depthCompare);
    t.blendMode    = uint32_t(a_pipe.blendMode);
    return t;
  }

  /// the same as LiteRS::detail::PackRGBA8 (host)
  static inline uint32_t PackRGBA8Host(float4 c)
  {
    auto cl = [](float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); };
    const uint32_t r = uint32_t(cl(c.x)*255.0f + 0.5f);
    const uint32_t g = uint32_t(cl(c.y)*255.0f + 0.5f);
    const uint32_t b = uint32_t(cl(c.z)*255.0f + 0.5f);
    const uint32_t a = uint32_t(cl(c.w)*255.0f + 0.5f);
    return r | (g << 8) | (b << 16) | (a << 24);
  }

#if defined(KSLICER_RS_DEVICE)
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  // device: port of LiteRS::detail
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  namespace dev
  {
    __device__ static inline int64_t FloorDiv(int64_t a, int64_t b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }
    __device__ static inline int64_t Min64(int64_t a, int64_t b) { return a < b ? a : b; }
    __device__ static inline int64_t Max64(int64_t a, int64_t b) { return a > b ? a : b; }
    __device__ static inline float   Clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

    __device__ static inline Rect IntersectD(const Rect& a, const Rect& b)
    {
      return Rect{ max(a.x0, b.x0), max(a.y0, b.y0), min(a.x1, b.x1), min(a.y1, b.y1) };
    }

    /// copies not interpolated words [INTERP, size) of varyings bit by bit
    template<int INTERP, typename W>
    __device__ static inline void CopyFlatWords(const W& a_src, W& a_dst)
    {
      constexpr int size = int(sizeof(W)/sizeof(uint32_t));
      const uint32_t* src = reinterpret_cast<const uint32_t*>(&a_src);
      uint32_t*       dst = reinterpret_cast<uint32_t*>(&a_dst);
      #pragma unroll
      for(int k = INTERP; k < size; k++)
        dst[k] = src[k];
    }

    __device__ static inline float4 Lerp4(const float4& a, const float4& b, float t)
    {
      return float4(__fadd_rn(a.x, __fmul_rn(__fsub_rn(b.x, a.x), t)), __fadd_rn(a.y, __fmul_rn(__fsub_rn(b.y, a.y), t)),
                    __fadd_rn(a.z, __fmul_rn(__fsub_rn(b.z, a.z), t)), __fadd_rn(a.w, __fmul_rn(__fsub_rn(b.w, a.w), t)));
    }

    template<int INTERP, typename W>
    __device__ static inline Vertex<W> Lerp(const Vertex<W>& a, const Vertex<W>& b, float t)
    {
      Vertex<W> res;
      res.pos = Lerp4(a.pos, b.pos, t);
      const float* pa = reinterpret_cast<const float*>(&a.attr);
      const float* pb = reinterpret_cast<const float*>(&b.attr);
      float*       pr = reinterpret_cast<float*>(&res.attr);
      #pragma unroll
      for(int k = 0; k < INTERP; k++)
        pr[k] = __fadd_rn(pa[k], __fmul_rn(__fsub_rn(pb[k], pa[k]), t));
      CopyFlatWords<INTERP>(a.attr, res.attr);
      return res;
    }

    __device__ static inline float PlaneDist(const float4& p, int a_plane)
    {
      switch(a_plane)
      {
        case 0:  return p.z;
        case 1:  return __fsub_rn(p.w, p.z);
        case 2:  return __fadd_rn(__fmul_rn(GUARD_BAND, p.w), p.x);
        case 3:  return __fsub_rn(__fmul_rn(GUARD_BAND, p.w), p.x);
        case 4:  return __fadd_rn(__fmul_rn(GUARD_BAND, p.w), p.y);
        default: return __fsub_rn(__fmul_rn(GUARD_BAND, p.w), p.y);
      };
    }

    __device__ static inline uint32_t OutCode(const float4& p)
    {
      return (p.x < -p.w ? 1u : 0u) | (p.x > p.w ? 2u : 0u) | (p.y < -p.w ? 4u : 0u) | (p.y > p.w ? 8u : 0u) |
             (p.z < 0.0f ? 16u : 0u) | (p.z > p.w ? 32u : 0u);
    }

    __device__ static inline bool NeedClipping(const float4& p)
    {
      for(int plane = 0; plane < 6; plane++)
        if(PlaneDist(p, plane) < 0.0f)
          return true;
      return false;
    }

    /// Sutherland-Hodgman clipping by near, far and guard band planes; returns the number of polygon vertices
    template<int INTERP, typename W>
    __device__ static int ClipTriangle(const Vertex<W>& a, const Vertex<W>& b, const Vertex<W>& c, Vertex<W> a_out[9])
    {
      Vertex<W> buff[9];
      Vertex<W>* src = a_out;
      Vertex<W>* dst = buff;
      src[0] = a; src[1] = b; src[2] = c;
      int num = 3;
      for(int plane = 0; plane < 6 && num > 0; plane++)
      {
        int outNum = 0;
        for(int i = 0; i < num; i++)
        {
          const Vertex<W>& p0 = src[i];
          const Vertex<W>& p1 = src[(i + 1) % num];
          const float d0 = PlaneDist(p0.pos, plane);
          const float d1 = PlaneDist(p1.pos, plane);
          if(d0 >= 0.0f)
            dst[outNum++] = p0;
          if((d0 >= 0.0f) != (d1 >= 0.0f))
            dst[outNum++] = Lerp<INTERP>(p0, p1, __fdiv_rn(d0, __fsub_rn(d0, d1)));
        }
        Vertex<W>* tmp = src; src = dst; dst = tmp;
        num = outNum;
      }
      if(src != a_out)
        for(int i = 0; i < num; i++)
          a_out[i] = src[i];
      return (num >= 3) ? num : 0;
    }

    /// viewport transform, culling and setup of edge functions; returns false if the triangle is culled, degenerate or out of scissor
    template<typename W>
    __device__ static bool SetupTriangle(const Vertex<W>& a_v0, const Vertex<W>& a_v1, const Vertex<W>& a_v2, const State& a_st, Triangle<W>& t)
    {
      const Vertex<W>* v[3] = {&a_v0, &a_v1, &a_v2};
      int64_t X[3], Y[3];
      float   z[3], invW[3];
      for(int i = 0; i < 3; i++)
      {
        invW[i]        = __fdiv_rn(1.0f, v[i]->pos.w);
        const float sx = __fadd_rn(__fmul_rn(__fmul_rn(v[i]->pos.x, invW[i]), a_st.vpScale[0]), a_st.vpOffset[0]);
        const float sy = __fadd_rn(__fmul_rn(__fmul_rn(v[i]->pos.y, invW[i]), a_st.vpScale[1]), a_st.vpOffset[1]);
        z[i]           = __fadd_rn(__fmul_rn(__fmul_rn(v[i]->pos.z, invW[i]), a_st.vpScale[2]), a_st.vpOffset[2]);
        X[i]           = __double2ll_rn(__dmul_rn(double(sx), double(SUBPIXEL_ONE)));
        Y[i]           = __double2ll_rn(__dmul_rn(double(sy), double(SUBPIXEL_ONE)));
      }

      int64_t area = (X[1] - X[0])*(Y[2] - Y[0]) - (Y[1] - Y[0])*(X[2] - X[0]);
      if(area == 0 && a_st.polygonMode == POLY_FILL)
        return false;

      if(area != 0)
      {
        const bool isFront = (a_st.frontFace == FRONT_CCW) ? (area < 0) : (area > 0);
        if((a_st.cullMode == CULL_BACK && !isFront) || (a_st.cullMode == CULL_FRONT && isFront))
          return false;
      }

      int idx[3] = {0, 1, 2};
      if(area < 0)
      {
        idx[1] = 2; idx[2] = 1;
        area = -area;
      }

      for(int i = 0; i < 3; i++)
      {
        const int     ia = idx[(i + 1) % 3];
        const int     ib = idx[(i + 2) % 3];
        const int64_t dx = X[ib] - X[ia];
        const int64_t dy = Y[ib] - Y[ia];
        t.A[i]    = -dy;
        t.B[i]    = dx;
        t.C[i]    = dy*X[ia] - dx*Y[ia];
        t.bias[i] = (dy < 0 || (dy == 0 && dx > 0)) ? 0 : -1;
        t.X[i]    = X[idx[i]];
        t.Y[i]    = Y[idx[i]];
        t.z[i]    = z[idx[i]];
        t.invW[i] = invW[idx[i]];
        t.attr[i] = v[idx[i]]->attr;
      }
      t.invArea = (area == 0) ? 0.0f : __double2float_rn(__ddiv_rn(1.0, double(area)));

      const int64_t minX = Min64(X[0], Min64(X[1], X[2]));
      const int64_t maxX = Max64(X[0], Max64(X[1], X[2]));
      const int64_t minY = Min64(Y[0], Min64(Y[1], Y[2]));
      const int64_t maxY = Max64(Y[0], Max64(Y[1], Y[2]));
      Rect bbox = Rect{ int(FloorDiv(minX, SUBPIXEL_ONE)),     int(FloorDiv(minY, SUBPIXEL_ONE)),
                        int(FloorDiv(maxX, SUBPIXEL_ONE)) + 1, int(FloorDiv(maxY, SUBPIXEL_ONE)) + 1 };
      if(a_st.polygonMode == POLY_FILL)
      {
        // a filled triangle covers only pixels whose centers are in its bounding box: pixels x with
        // minX <= x*ONE + ONE/2 <= maxX; a small triangle between pixel centers gets an empty box and is culled here, before
        // binning (lines and points of LINE/POINT modes may cover pixels without centers in the box: their box stays)
        constexpr int64_t HALF = SUBPIXEL_ONE/2;
        bbox = Rect{ int(FloorDiv(minX - HALF + SUBPIXEL_ONE - 1, SUBPIXEL_ONE)), int(FloorDiv(minY - HALF + SUBPIXEL_ONE - 1, SUBPIXEL_ONE)),
                     int(FloorDiv(maxX - HALF, SUBPIXEL_ONE)) + 1,                int(FloorDiv(maxY - HALF, SUBPIXEL_ONE)) + 1 };
      }
      t.bbox = IntersectD(bbox, a_st.scissor);
      return (t.bbox.x0 < t.bbox.x1 && t.bbox.y0 < t.bbox.y1);
    }

    __device__ static inline bool Compare(uint32_t op, float a, float b)
    {
      switch(op)
      {
        case CMP_NEVER:            return false;
        case CMP_LESS:             return a <  b;
        case CMP_EQUAL:            return a == b;
        case CMP_LESS_OR_EQUAL:    return a <= b;
        case CMP_GREATER:          return a >  b;
        case CMP_NOT_EQUAL:        return a != b;
        case CMP_GREATER_OR_EQUAL: return a >= b;
        default:                   return true;
      };
    }

    template<int INTERP, typename W>
    __device__ static inline void Interpolate(const Triangle<W>& t, float b0, float b1, float b2, W& a_res)
    {
      const float q0 = __fmul_rn(b0, t.invW[0]);
      const float q1 = __fmul_rn(b1, t.invW[1]);
      const float q2 = __fmul_rn(b2, t.invW[2]);
      const float s  = __fdiv_rn(1.0f, __fadd_rn(__fadd_rn(q0, q1), q2));
      const float p0 = __fmul_rn(q0, s), p1 = __fmul_rn(q1, s), p2 = __fmul_rn(q2, s);
      const float* a0 = reinterpret_cast<const float*>(&t.attr[0]);
      const float* a1 = reinterpret_cast<const float*>(&t.attr[1]);
      const float* a2 = reinterpret_cast<const float*>(&t.attr[2]);
      float*       r  = reinterpret_cast<float*>(&a_res);
      #pragma unroll
      for(int k = 0; k < INTERP; k++)
        r[k] = __fadd_rn(__fadd_rn(__fmul_rn(p0, a0[k]), __fmul_rn(p1, a1[k])), __fmul_rn(p2, a2[k]));
      CopyFlatWords<INTERP>(t.attr[0], a_res);
    }

    __device__ static inline uint32_t PackRGBA8(float4 c)
    {
      const uint32_t r = uint32_t(__fadd_rn(__fmul_rn(Clamp01(c.x), 255.0f), 0.5f));
      const uint32_t g = uint32_t(__fadd_rn(__fmul_rn(Clamp01(c.y), 255.0f), 0.5f));
      const uint32_t b = uint32_t(__fadd_rn(__fmul_rn(Clamp01(c.z), 255.0f), 0.5f));
      const uint32_t a = uint32_t(__fadd_rn(__fmul_rn(Clamp01(c.w), 255.0f), 0.5f));
      return r | (g << 8) | (b << 16) | (a << 24);
    }

    __device__ static inline float4 UnpackRGBA8(uint32_t c)
    {
      const float s = 1.0f/255.0f;
      return float4(__fmul_rn(float(c & 0xFF), s), __fmul_rn(float((c >> 8) & 0xFF), s), __fmul_rn(float((c >> 16) & 0xFF), s), __fmul_rn(float(c >> 24), s));
    }

    __device__ static inline float BlendAlpha(float s, float a, float d) { return __fadd_rn(__fmul_rn(s, a), __fmul_rn(d, __fsub_rn(1.0f, a))); }

    __device__ static inline float4 Blend(uint32_t a_mode, float4 a_src, float4 a_dst)
    {
      switch(a_mode)
      {
        case BLEND_ALPHA: return float4(BlendAlpha(a_src.x, a_src.w, a_dst.x), BlendAlpha(a_src.y, a_src.w, a_dst.y),
                                        BlendAlpha(a_src.z, a_src.w, a_dst.z), __fadd_rn(a_src.w, __fmul_rn(a_dst.w, __fsub_rn(1.0f, a_src.w))));
        case BLEND_ADD:   return float4(__fadd_rn(a_src.x, a_dst.x), __fadd_rn(a_src.y, a_dst.y), __fadd_rn(a_src.z, a_dst.z), __fadd_rn(a_src.w, a_dst.w));
        default:          return a_src;
      };
    }

    /// is pixel (x,y) on edge 'e' of the triangle (DDA of LiteRS::detail::RasterizeLines inside a_rect); b: barycentrics of the pixel
    template<typename W>
    __device__ static bool LinePixel(const Triangle<W>& t, int e, const Rect& a_rect, int x, int y, float b[3])
    {
      const double invSub = 1.0 / double(SUBPIXEL_ONE);
      int ia = e;
      int ib = (e + 1) % 3;
      const double x0 = __dmul_rn(double(t.X[ia]), invSub);
      const double y0 = __dmul_rn(double(t.Y[ia]), invSub);
      const double x1 = __dmul_rn(double(t.X[ib]), invSub);
      const double y1 = __dmul_rn(double(t.Y[ib]), invSub);

      const bool xMajor = fabs(__dsub_rn(x1, x0)) >= fabs(__dsub_rn(y1, y0));
      double m0 = xMajor ? x0 : y0;
      double m1 = xMajor ? x1 : y1;
      double n0 = xMajor ? y0 : x0;
      double n1 = xMajor ? y1 : x1;
      const int rM0 = xMajor ? a_rect.x0 : a_rect.y0;
      const int rM1 = xMajor ? a_rect.x1 : a_rect.y1;
      const int rN0 = xMajor ? a_rect.y0 : a_rect.x0;
      const int rN1 = xMajor ? a_rect.y1 : a_rect.x1;
      const int pm  = xMajor ? x : y;
      const int pn  = xMajor ? y : x;

      if(m0 > m1)
      {
        int ti = ia; ia = ib; ib = ti;
        double tm = m0; m0 = m1; m1 = tm;
        double tn = n0; n0 = n1; n1 = tn;
      }
      const double dm = __dsub_rn(m1, m0);
      const double dn = __dsub_rn(n1, n0);
      b[0] = b[1] = b[2] = 0.0f;

      if(dm == 0.0)
      {
        const int m = int(floor(m0));
        const int n = int(floor(n0));
        if(m == pm && n == pn && m >= rM0 && m < rM1 && n >= rN0 && n < rN1)
        {
          b[ia] = 1.0f;
          return true;
        }
        return false;
      }

      double u0 = 0.0, u1 = 1.0;
      if(dn != 0.0)
      {
        double t0 = __ddiv_rn(__dsub_rn(double(rN0), n0), dn);
        double t1 = __ddiv_rn(__dsub_rn(double(rN1), n0), dn);
        if(t0 > t1)
        {
          double tt = t0; t0 = t1; t1 = tt;
        }
        u0 = fmax(u0, t0);
        u1 = fmin(u1, t1);
        if(u0 > u1)
          return false;
      }
      else if(n0 < double(rN0) || n0 >= double(rN1))
        return false;

      const int mStart = max(rM0,     int(floor(__dadd_rn(m0, __dmul_rn(u0, dm)))));
      const int mEnd   = min(rM1 - 1, int(floor(__dadd_rn(m0, __dmul_rn(u1, dm)))));
      if(pm < mStart || pm > mEnd)
        return false;
      const double invDm = __ddiv_rn(1.0, dm);
      double u = __dmul_rn(__dsub_rn(__dadd_rn(double(pm), 0.5), m0), invDm);
      u = (u < 0.0) ? 0.0 : (u > 1.0 ? 1.0 : u);
      const int n = int(floor(__dadd_rn(n0, __dmul_rn(u, dn))));
      if(n != pn || n < rN0 || n >= rN1)
        return false;
      b[ia] = float(__dsub_rn(1.0, u));
      b[ib] = float(u);
      return true;
    }

    /// may the triangle cover pixels of rectangle a_r: the maximum of every edge function over pixel centers of a_r
    template<typename W>
    __device__ static inline bool MayCover(const Triangle<W>& t, const Rect& a_r)
    {
      const int64_t px0 = int64_t(a_r.x0)*SUBPIXEL_ONE + SUBPIXEL_ONE/2, px1 = int64_t(a_r.x1 - 1)*SUBPIXEL_ONE + SUBPIXEL_ONE/2;
      const int64_t py0 = int64_t(a_r.y0)*SUBPIXEL_ONE + SUBPIXEL_ONE/2, py1 = int64_t(a_r.y1 - 1)*SUBPIXEL_ONE + SUBPIXEL_ONE/2;
      for(int i = 0; i < 3; i++)
      {
        const int64_t e = Max64(t.A[i]*px0, t.A[i]*px1) + Max64(t.B[i]*py0, t.B[i]*py1) + t.C[i];
        if(e + t.bias[i] < 0)
          return false;
      }
      return true;
    }

    /// calls a_fn(tileIndex) for every tile which the triangle may cover (in the order of tiles)
    template<typename W, typename Fn>
    __device__ static inline void ForEachTile(const Triangle<W>& t, const State& a_st, int a_tilesX, Fn a_fn)
    {
      const Rect& bb = t.bbox;
      if(bb.x0 >= bb.x1 || bb.y0 >= bb.y1)
        return;
      const bool fill = (a_st.polygonMode == POLY_FILL);
      for(int ty = (bb.y0 >> TILE_SHIFT); ty <= ((bb.y1 - 1) >> TILE_SHIFT); ty++)
        for(int tx = (bb.x0 >> TILE_SHIFT); tx <= ((bb.x1 - 1) >> TILE_SHIFT); tx++)
        {
          const Rect r = IntersectD(bb, Rect{tx*TILE_SIZE, ty*TILE_SIZE, (tx + 1)*TILE_SIZE, (ty + 1)*TILE_SIZE});
          if(!fill || MayCover(t, r))
            a_fn(uint32_t(ty*a_tilesX + tx));
        }
    }
  };

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  // kernels
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  /// numbers of a batch which the host reads back: the size of the spill buffer and of the pair buffers
  struct Counters
  {
    uint32_t spillNum;
    uint32_t pairNum;
  };

  template<typename Draw>
  __global__ void SetupKernel(Draw a_draw, State a_st, uint32_t a_first, uint32_t a_num, Triangle<typename Draw::W>* a_tris,
                              Triangle<typename Draw::W>* a_spill, uint32_t a_spillCapacity, uint32_t* a_spillStart, uint32_t* a_spillCount,
                              Counters* a_counters)
  {
    typedef typename Draw::W W;
    constexpr int INTERP = Draw::INTERP_WORDS;
    const uint32_t t = blockIdx.x*blockDim.x + threadIdx.x;
    if(t >= a_num)
      return;
    const Vertex<W> v0 = a_draw.VS(a_first + t, 0);
    const Vertex<W> v1 = a_draw.VS(a_first + t, 1);
    const Vertex<W> v2 = a_draw.VS(a_first + t, 2);

    Triangle<W> tri;
    bool     hasMain  = false;
    uint32_t extraNum = 0;
    a_spillCount[t] = 0;
    if((dev::OutCode(v0.pos) & dev::OutCode(v1.pos) & dev::OutCode(v2.pos)) == 0)
    {
      if(!dev::NeedClipping(v0.pos) && !dev::NeedClipping(v1.pos) && !dev::NeedClipping(v2.pos))
        hasMain = dev::SetupTriangle(v0, v1, v2, a_st, tri);
      else
      {
        Vertex<W> poly[9];
        const int num = dev::ClipTriangle<INTERP>(v0, v1, v2, poly);
        for(int i = 0; i < num; i++)
          dev::CopyFlatWords<INTERP>(v0.attr, poly[i].attr);
        uint32_t start = 0;
        for(int i = 1; i + 1 < num; i++)
        {
          Triangle<W> sub;
          if(!dev::SetupTriangle(poly[0], poly[i], poly[i + 1], a_st, sub))
            continue;
          if(!hasMain)
          {
            tri     = sub;
            hasMain = true;
            continue;
          }
          if(extraNum == 0)
            start = atomicAdd(&a_counters->spillNum, uint32_t(num - 2)); // an upper bound of the extra triangles of this one
          if(start + extraNum < a_spillCapacity)
            a_spill[start + extraNum] = sub;
          extraNum++;
        }
        a_spillStart[t] = start;
        a_spillCount[t] = extraNum;
      }
    }
    if(!hasMain)
      tri.bbox = Rect{0, 0, 0, 0};
    a_tris[t] = tri;
  }

  template<typename W>
  __global__ void CountPairsKernel(State a_st, uint32_t a_num, const Triangle<W>* a_tris, const Triangle<W>* a_spill, uint32_t a_spillCapacity,
                                   const uint32_t* a_spillStart, const uint32_t* a_spillCount, int a_tilesX, uint32_t* a_pairCount)
  {
    const uint32_t t = blockIdx.x*blockDim.x + threadIdx.x;
    if(t >= a_num)
      return;
    uint32_t count = 0;
    auto add = [&](uint32_t) { count++; };
    dev::ForEachTile(a_tris[t], a_st, a_tilesX, add);
    for(uint32_t k = 0; k < a_spillCount[t]; k++)
      if(a_spillStart[t] + k < a_spillCapacity)
        dev::ForEachTile(a_spill[a_spillStart[t] + k], a_st, a_tilesX, add);
    a_pairCount[t] = count;
  }

  __global__ static void PairTotalKernel(uint32_t a_num, const uint32_t* a_pairCount, const uint32_t* a_pairOffset, Counters* a_counters)
  {
    a_counters->pairNum = (a_num == 0) ? 0 : a_pairOffset[a_num - 1] + a_pairCount[a_num - 1];
  }

  /// pair values: index of the main triangle 't' or a_num + index in the spill buffer
  template<typename W>
  __global__ void WritePairsKernel(State a_st, uint32_t a_num, const Triangle<W>* a_tris, const Triangle<W>* a_spill, const uint32_t* a_spillStart,
                                   const uint32_t* a_spillCount, int a_tilesX, const uint32_t* a_pairOffset, uint32_t* a_keys, uint32_t* a_vals)
  {
    const uint32_t t = blockIdx.x*blockDim.x + threadIdx.x;
    if(t >= a_num)
      return;
    uint32_t pos = a_pairOffset[t];
    uint32_t val = t;
    auto emit = [&](uint32_t a_tile) { a_keys[pos] = a_tile; a_vals[pos] = val; pos++; };
    dev::ForEachTile(a_tris[t], a_st, a_tilesX, emit);
    for(uint32_t k = 0; k < a_spillCount[t]; k++)
    {
      val = a_num + a_spillStart[t] + k;
      dev::ForEachTile(a_spill[a_spillStart[t] + k], a_st, a_tilesX, emit);
    }
  }

  __global__ static void TileRangesKernel(uint32_t a_pairNum, const uint32_t* a_keys, uint32_t* a_tileStart, uint32_t* a_tileEnd)
  {
    const uint32_t k = blockIdx.x*blockDim.x + threadIdx.x;
    if(k >= a_pairNum)
      return;
    const uint32_t key = a_keys[k];
    if(k == 0 || a_keys[k - 1] != key)
      a_tileStart[key] = k;
    if(k + 1 == a_pairNum || a_keys[k + 1] != key)
      a_tileEnd[key] = k + 1;
  }

  /// colors and depth of the pixel of a thread, loaded on the first access and written at the end of the raster kernel
  template<typename Tgt>
  struct PixelState
  {
    float    depth;
    float4   colorF[MAX_COLOR_TARGETS];
    uint32_t colorU[MAX_COLOR_TARGETS];
    uint4    colorU4[MAX_COLOR_TARGETS];
    uint32_t loaded;   ///< bit i: color target i, bit 4: depth
    uint32_t written;
  };

  template<typename Draw, typename Tgt>
  __device__ static inline void ShadeFragment(const Draw& a_draw, const Tgt& a_tgt, const State& a_st, const Triangle<typename Draw::W>& tri,
                                              int x, int y, float b0, float b1, float b2, PixelState<Tgt>& ps)
  {
    typedef typename Draw::W W;
    if constexpr(Tgt::HAS_DEPTH)
    {
      if(a_st.depthTest != 0)
      {
        const float z = __fadd_rn(__fadd_rn(__fmul_rn(b0, tri.z[0]), __fmul_rn(b1, tri.z[1])), __fmul_rn(b2, tri.z[2]));
        if((ps.loaded & 16u) == 0)
        {
          ps.depth   = a_tgt.LoadDepth(x, y);
          ps.loaded |= 16u;
        }
        if(!dev::Compare(a_st.depthCompare, z, ps.depth))
          return;
        if(a_st.depthWrite != 0)
        {
          ps.depth    = z;
          ps.written |= 16u;
        }
      }
    }
    if constexpr(Draw::HAS_PS)
    {
      typedef typename Draw::PSOut PSOut;
      static_assert(sizeof(PSOut) % sizeof(float4) == 0, "kslicer_rs: pixel shader must return float4/uint4 or a struct of these");
      constexpr int N = int(sizeof(PSOut)/sizeof(float4));
      static_assert(N <= MAX_COLOR_TARGETS, "kslicer_rs: too many color targets");
      W in;
      dev::Interpolate<Draw::INTERP_WORDS>(tri, b0, b1, b2, in);
      const PSOut out = a_draw.PS(in);
      const unsigned char* colors = reinterpret_cast<const unsigned char*>(&out);
      #pragma unroll
      for(int i = 0; i < N; i++)
      {
        const uint32_t bit = 1u << i;
        if(Tgt::Format(i) == TGT_RGBA32UI)
        {
          memcpy(&ps.colorU4[i], colors + i*sizeof(float4), sizeof(uint4));
          ps.written |= bit;
        }
        else if(Tgt::Format(i) == TGT_RGBA32F || Tgt::Format(i) == TGT_RGBA8)
        {
          float4 c;
          memcpy(&c, colors + i*sizeof(float4), sizeof(float4));
          if(a_st.blendMode != BLEND_NONE && (ps.loaded & bit) == 0)
          {
            if(Tgt::Format(i) == TGT_RGBA32F)
              ps.colorF[i] = a_tgt.LoadF(i, x, y);
            else
              ps.colorU[i] = a_tgt.LoadU(i, x, y);
            ps.loaded |= bit;
          }
          if(Tgt::Format(i) == TGT_RGBA32F)
          {
            ps.colorF[i] = (a_st.blendMode == BLEND_NONE) ? c : dev::Blend(a_st.blendMode, c, ps.colorF[i]);
            ps.loaded   |= bit;
          }
          else
          {
            ps.colorU[i] = dev::PackRGBA8((a_st.blendMode == BLEND_NONE) ? c : dev::Blend(a_st.blendMode, c, dev::UnpackRGBA8(ps.colorU[i])));
            ps.loaded   |= bit;
          }
          ps.written |= bit;
        }
      }
    }
  }

  template<typename Draw, typename Tgt, int BATCH>
  __global__ void __launch_bounds__(TILE_SIZE*TILE_SIZE) RasterKernel(Draw a_draw, Tgt a_tgt, State a_st, uint32_t a_num,
                                                                      const Triangle<typename Draw::W>* a_tris, const Triangle<typename Draw::W>* a_spill,
                                                                      const uint32_t* a_vals, const uint32_t* a_tileStart, const uint32_t* a_tileEnd, int a_tilesX)
  {
    typedef typename Draw::W W;
    typedef Triangle<W>      Tri;
    constexpr int TRI_WORDS = int(sizeof(Tri)/sizeof(uint32_t));
    __shared__ uint64_t s_triMem[(BATCH*TRI_WORDS + 1)/2]; // int64 fields of triangles are aligned
    uint32_t* s_tris = reinterpret_cast<uint32_t*>(s_triMem);

    const uint32_t tile  = blockIdx.x;
    const uint32_t start = a_tileStart[tile];
    const uint32_t end   = a_tileEnd[tile];
    if(start >= end)
      return;

    const int  tid    = int(threadIdx.y*TILE_SIZE + threadIdx.x);
    const int  x      = int(tile % uint32_t(a_tilesX))*TILE_SIZE + int(threadIdx.x);
    const int  y      = int(tile / uint32_t(a_tilesX))*TILE_SIZE + int(threadIdx.y);
    const Rect& sc    = a_st.scissor;
    const bool active = (x >= sc.x0 && x < sc.x1 && y >= sc.y0 && y < sc.y1);
    const int64_t px  = int64_t(x)*SUBPIXEL_ONE + SUBPIXEL_ONE/2;
    const int64_t py  = int64_t(y)*SUBPIXEL_ONE + SUBPIXEL_ONE/2;

    PixelState<Tgt> ps;
    ps.loaded  = 0;
    ps.written = 0;

    for(uint32_t first = start; first < end; first += BATCH)
    {
      const int count = int(min(uint32_t(BATCH), end - first));
      for(int w = tid; w < count*TRI_WORDS; w += TILE_SIZE*TILE_SIZE)
      {
        const int      k   = w / TRI_WORDS;
        const uint32_t id  = a_vals[first + uint32_t(k)];
        const Tri*     src = (id < a_num) ? a_tris + id : a_spill + (id - a_num);
        s_tris[w] = reinterpret_cast<const uint32_t*>(src)[w - k*TRI_WORDS];
      }
      __syncthreads();
      if(active)
      {
        for(int k = 0; k < count; k++)
        {
          const Tri& t = reinterpret_cast<const Tri*>(s_tris)[k];
          const Rect r = dev::IntersectD(t.bbox, sc);
          if(x < r.x0 || x >= r.x1 || y < r.y0 || y >= r.y1)
            continue;
          if(a_st.polygonMode == POLY_FILL)
          {
            const int64_t e0 = t.A[0]*px + t.B[0]*py + t.C[0];
            const int64_t e1 = t.A[1]*px + t.B[1]*py + t.C[1];
            const int64_t e2 = t.A[2]*px + t.B[2]*py + t.C[2];
            if(((e0 + t.bias[0]) | (e1 + t.bias[1]) | (e2 + t.bias[2])) >= 0)
              ShadeFragment(a_draw, a_tgt, a_st, t, x, y, __fmul_rn(float(e0), t.invArea), __fmul_rn(float(e1), t.invArea), __fmul_rn(float(e2), t.invArea), ps);
          }
          else if(a_st.polygonMode == POLY_LINE)
          {
            for(int e = 0; e < 3; e++)
            {
              float b[3];
              if(dev::LinePixel(t, e, r, x, y, b))
                ShadeFragment(a_draw, a_tgt, a_st, t, x, y, b[0], b[1], b[2], ps);
            }
          }
          else
          {
            for(int i = 0; i < 3; i++)
              if(int(dev::FloorDiv(t.X[i], SUBPIXEL_ONE)) == x && int(dev::FloorDiv(t.Y[i], SUBPIXEL_ONE)) == y)
              {
                float b[3] = {0.0f, 0.0f, 0.0f};
                b[i] = 1.0f;
                ShadeFragment(a_draw, a_tgt, a_st, t, x, y, b[0], b[1], b[2], ps);
              }
          }
        }
      }
      __syncthreads();
    }

    if(!active)
      return;
    if constexpr(Tgt::HAS_DEPTH)
      if(ps.written & 16u)
        a_tgt.StoreDepth(x, y, ps.depth);
    #pragma unroll
    for(int i = 0; i < MAX_COLOR_TARGETS; i++)
    {
      if((ps.written & (1u << i)) == 0)
        continue;
      if(Tgt::Format(i) == TGT_RGBA32F)
        a_tgt.StoreF(i, x, y, ps.colorF[i]);
      else if(Tgt::Format(i) == TGT_RGBA8)
        a_tgt.StoreU(i, x, y, ps.colorU[i]);
      else if(Tgt::Format(i) == TGT_RGBA32UI)
        a_tgt.StoreU4(i, x, y, ps.colorU4[i]);
    }
  }

  template<typename Tgt>
  __global__ void ClearKernel(Tgt a_tgt, int a_width, int a_height, float4 a_color, uint32_t a_colorRGBA8, uint4 a_colorUint, float a_depth)
  {
    const int x = int(blockIdx.x*blockDim.x + threadIdx.x);
    const int y = int(blockIdx.y*blockDim.y + threadIdx.y);
    if(x >= a_width || y >= a_height)
      return;
    for(int i = 0; i < MAX_COLOR_TARGETS; i++)
    {
      if(Tgt::Format(i) == TGT_RGBA32F)
        a_tgt.StoreF(i, x, y, a_color);
      else if(Tgt::Format(i) == TGT_RGBA8)
        a_tgt.StoreU(i, x, y, a_colorRGBA8);
      else if(Tgt::Format(i) == TGT_RGBA32UI)
        a_tgt.StoreU4(i, x, y, a_colorUint);
    }
    if constexpr(Tgt::HAS_DEPTH)
      a_tgt.StoreDepth(x, y, a_depth);
  }

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  // host: buffers and the sequence of kernels of a draw
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  typedef KSLICER_RS_API(Stream_t) StreamT;

  static inline void Check(KSLICER_RS_API(Error_t) a_err, const char* a_what)
  {
    if(a_err != KSLICER_RS_API(Success))
      throw std::runtime_error(std::string("kslicer_rs: ") + a_what + ": " + KSLICER_RS_API(GetErrorString)(a_err));
  }

  /// device buffer which keeps its memory between draws and grows when needed
  struct RawBuffer
  {
    void*  ptr      = nullptr;
    size_t capacity = 0;
    void* Get(size_t a_bytes)
    {
      if(a_bytes > capacity)
      {
        if(ptr != nullptr)
          Check(KSLICER_RS_API(Free)(ptr), "free");
        capacity = a_bytes + a_bytes/4;
        Check(KSLICER_RS_API(Malloc)(&ptr, capacity), "malloc");
      }
      return ptr;
    }
    ~RawBuffer() { if(ptr != nullptr) KSLICER_RS_API(Free)(ptr); }
  };

  /// buffers of draws; one object for all draws of a class (draws are executed one after another)
  struct Buffers
  {
    RawBuffer tris, spill, spillStart, spillCount, pairCount, pairOffset, keys[2], vals[2], tileStart, tileEnd, counters, temp, drawCounts;
    uint32_t  spillCapacity = 4096; ///< triangles of clipping in one batch, grows when needed
    Counters* hostCounters  = nullptr;
    uint32_t* hostDrawCounts = nullptr;
    ~Buffers()
    {
      if(hostCounters != nullptr)
        KSLICER_RS_API(FreeHost)(hostCounters);
      if(hostDrawCounts != nullptr)
        KSLICER_RS_API(FreeHost)(hostDrawCounts);
    }
  };

  template<typename T> static inline T* Typed(RawBuffer& a_buf, size_t a_count) { return reinterpret_cast<T*>(a_buf.Get((a_count == 0 ? 1 : a_count)*sizeof(T))); }

  /// counts of a draw (vertex or index count, instance count) which a_launch(uint32_t* a_out) computes on the device; the host
  /// waits for them, as for the sizes of buffers of a draw
  template<typename Launch>
  static void ReadDrawCounts(Buffers& b, Launch a_launch, uint32_t a_counts[2], StreamT a_stream)
  {
    if(b.hostDrawCounts == nullptr)
      Check(KSLICER_RS_API(MallocHost)(reinterpret_cast<void**>(&b.hostDrawCounts), 2*sizeof(uint32_t)), "malloc host");
    uint32_t* counts = Typed<uint32_t>(b.drawCounts, 2);
    a_launch(counts);
    Check(KSLICER_RS_API(GetLastError)(), "draw counts");
    Check(KSLICER_RS_API(MemcpyAsync)(b.hostDrawCounts, counts, 2*sizeof(uint32_t), KSLICER_RS_API(MemcpyDeviceToHost), a_stream), "copy");
    Check(KSLICER_RS_API(StreamSynchronize)(a_stream), "sync");
    a_counts[0] = b.hostDrawCounts[0];
    a_counts[1] = b.hostDrawCounts[1];
  }

  /// clears all targets of a pipeline (the whole images, as LiteRS::Clear)
  template<typename Tgt>
  static void Clear(const Tgt& a_tgt, int a_width, int a_height, float4 a_color, uint4 a_colorUint, float a_depth, StreamT a_stream)
  {
    const dim3 block(16, 16);
    const dim3 grid((a_width + 15)/16, (a_height + 15)/16);
    ClearKernel<Tgt><<<grid, block, 0, a_stream>>>(a_tgt, a_width, a_height, a_color, PackRGBA8Host(a_color), a_colorUint, a_depth);
    Check(KSLICER_RS_API(GetLastError)(), "ClearKernel");
  }

  /// draws a_triNum triangles: Draw::VS(triId, corner) for triId in [0, a_triNum); waits for the GPU once for every batch (sizes of buffers)
  template<typename Draw, typename Tgt>
  static void DrawTriangles(Buffers& b, const Draw& a_draw, const Tgt& a_tgt, const State& a_st, uint32_t a_triNum, StreamT a_stream)
  {
    typedef typename Draw::W W;
    typedef Triangle<W>      Tri;
    if(a_triNum == 0 || a_st.scissor.x0 >= a_st.scissor.x1 || a_st.scissor.y0 >= a_st.scissor.y1)
      return;
    constexpr int    TRI_BYTES = int(sizeof(Tri));
    constexpr int    BATCH_SM  = (32*1024/TRI_BYTES) < 1 ? 1 : (32*1024/TRI_BYTES); // triangles in shared memory of the raster kernel
    const uint32_t   batch     = uint32_t(std::max<size_t>(4096, std::min<size_t>(size_t(1) << 20, (size_t(64) << 20)/sizeof(Tri))));
    const int        tilesX    = (a_st.width  + TILE_SIZE - 1)/TILE_SIZE;
    const int        tilesY    = (a_st.height + TILE_SIZE - 1)/TILE_SIZE;
    const uint32_t   tileNum   = uint32_t(tilesX*tilesY);
    int keyBits = 1;
    while((1u << keyBits) < tileNum)
      keyBits++;
    if(b.hostCounters == nullptr)
      Check(KSLICER_RS_API(MallocHost)(reinterpret_cast<void**>(&b.hostCounters), sizeof(Counters)), "malloc host");

    for(uint32_t first = 0; first < a_triNum; first += batch)
    {
      const uint32_t num        = std::min(batch, a_triNum - first);
      const uint32_t threads    = 128;
      const uint32_t blocks     = (num + threads - 1)/threads;
      Tri*      tris       = Typed<Tri>(b.tris, num);
      uint32_t* spillStart = Typed<uint32_t>(b.spillStart, num);
      uint32_t* spillCount = Typed<uint32_t>(b.spillCount, num);
      uint32_t* pairCount  = Typed<uint32_t>(b.pairCount, num);
      uint32_t* pairOffset = Typed<uint32_t>(b.pairOffset, num);
      Counters* counters   = Typed<Counters>(b.counters, 1);

      for(;;) // once, or twice if the spill buffer was too small
      {
        Tri* spill = Typed<Tri>(b.spill, b.spillCapacity);
        Check(KSLICER_RS_API(MemsetAsync)(counters, 0, sizeof(Counters), a_stream), "memset");
        SetupKernel<Draw><<<blocks, threads, 0, a_stream>>>(a_draw, a_st, first, num, tris, spill, b.spillCapacity, spillStart, spillCount, counters);
        Check(KSLICER_RS_API(GetLastError)(), "SetupKernel");
        CountPairsKernel<W><<<blocks, threads, 0, a_stream>>>(a_st, num, tris, spill, b.spillCapacity, spillStart, spillCount, tilesX, pairCount);
        Check(KSLICER_RS_API(GetLastError)(), "CountPairsKernel");
        size_t tempSize = 0;
        Check(kslicer_rs_cub::DeviceScan::ExclusiveSum(nullptr, tempSize, pairCount, pairOffset, num, a_stream), "scan");
        Check(kslicer_rs_cub::DeviceScan::ExclusiveSum(b.temp.Get(tempSize), tempSize, pairCount, pairOffset, num, a_stream), "scan");
        PairTotalKernel<<<1, 1, 0, a_stream>>>(num, pairCount, pairOffset, counters);
        Check(KSLICER_RS_API(MemcpyAsync)(b.hostCounters, counters, sizeof(Counters), KSLICER_RS_API(MemcpyDeviceToHost), a_stream), "copy");
        Check(KSLICER_RS_API(StreamSynchronize)(a_stream), "sync");
        if(b.hostCounters->spillNum <= b.spillCapacity)
          break;
        b.spillCapacity = b.hostCounters->spillNum + b.hostCounters->spillNum/4;
      }
      const uint32_t pairNum = b.hostCounters->pairNum;
      if(pairNum == 0)
        continue;

      Tri*      spill = reinterpret_cast<Tri*>(b.spill.ptr);
      uint32_t* keys0 = Typed<uint32_t>(b.keys[0], pairNum);
      uint32_t* keys1 = Typed<uint32_t>(b.keys[1], pairNum);
      uint32_t* vals0 = Typed<uint32_t>(b.vals[0], pairNum);
      uint32_t* vals1 = Typed<uint32_t>(b.vals[1], pairNum);
      WritePairsKernel<W><<<blocks, threads, 0, a_stream>>>(a_st, num, tris, spill, spillStart, spillCount, tilesX, pairOffset, keys0, vals0);
      Check(KSLICER_RS_API(GetLastError)(), "WritePairsKernel");

      kslicer_rs_cub::DoubleBuffer<uint32_t> keys(keys0, keys1), vals(vals0, vals1);
      size_t tempSize = 0;
      Check(kslicer_rs_cub::DeviceRadixSort::SortPairs(nullptr, tempSize, keys, vals, int(pairNum), 0, keyBits, a_stream), "sort");
      Check(kslicer_rs_cub::DeviceRadixSort::SortPairs(b.temp.Get(tempSize), tempSize, keys, vals, int(pairNum), 0, keyBits, a_stream), "sort");

      uint32_t* tileStart = Typed<uint32_t>(b.tileStart, tileNum);
      uint32_t* tileEnd   = Typed<uint32_t>(b.tileEnd, tileNum);
      Check(KSLICER_RS_API(MemsetAsync)(tileStart, 0, tileNum*sizeof(uint32_t), a_stream), "memset");
      Check(KSLICER_RS_API(MemsetAsync)(tileEnd,   0, tileNum*sizeof(uint32_t), a_stream), "memset");
      TileRangesKernel<<<(pairNum + 255)/256, 256, 0, a_stream>>>(pairNum, keys.Current(), tileStart, tileEnd);
      Check(KSLICER_RS_API(GetLastError)(), "TileRangesKernel");

      RasterKernel<Draw, Tgt, BATCH_SM><<<tileNum, dim3(TILE_SIZE, TILE_SIZE), 0, a_stream>>>(a_draw, a_tgt, a_st, num, tris, spill, vals.Current(), tileStart, tileEnd, tilesX);
      Check(KSLICER_RS_API(GetLastError)(), "RasterKernel");
    }
  }
#endif // KSLICER_RS_DEVICE
};
