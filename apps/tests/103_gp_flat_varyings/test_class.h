#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
#include "Image2d.h"
#include "raster.h"

using LiteMath::float4;
using LiteMath::int2;
using LiteMath::uint4;
using LiteMath::clamp;
using LiteImage::Image2D;

/// interpolated varyings
struct GridVaryings
{
  float4 color;
  float  shade;
};

/// not interpolated data: a pixel gets the values of the first vertex of its triangle
struct GridFlat
{
  uint32_t firstId; ///< id of the vertex
  int2     cell;    ///< signed
  uint4    bits;    ///< all 32 bits must be kept: values do not fit float exactly
  float    tint;    ///< float data can also be flat
};

/**
\brief Indexed grid with shared vertices: every vertex writes its own id to not interpolated data (GridFlat), so the color
       of a triangle shows which vertex is the first one (provoking vertex) and that the values are not interpolated.
*/
class FlatRender
{
public:
  FlatRender() {}
  virtual ~FlatRender() {}

  void SetViewport(int a_width, int a_height); ///< host only: images, pipeline state and geometry

  virtual void Render(int a_width, int a_height, float a_angle, uint32_t* a_out [[size("a_width*a_height")]]);

  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]);

protected:

  float4 kernelVS_Grid(uint32_t a_vertId, float a_angle, GridVaryings* a_out, GridFlat* a_flat) const;
  float4 kernelPS_Grid(const GridVaryings& a_in, const GridFlat& a_flat) const;
  virtual void kernel2D_ToOutput(int a_width, int a_height, uint32_t* a_out);

  std::vector<float4>   m_positions;
  std::vector<uint32_t> m_indices;
  Image2D<float4>       m_color;
  Image2D<float>        m_depth;
  LiteRS::Pipeline      m_pipeline;
  float                 m_timeRender = 0.0f;
};
