#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
#include "Image2d.h"
#include "raster.h"

using LiteMath::float4;
using LiteMath::int2;
using LiteMath::clamp;
using LiteImage::Image2D;

struct ColorVaryings  // vertex shader output, pixel shader input
{
  float4 color;
};

/**
\brief The same triangles drawn by two graphics pipelines: LiteRS::PolygonMode::LINE with back face culling and
       LiteRS::PolygonMode::POINT without culling, each into its own color target; then an ordinary kernel reads both images.
*/
class PolygonModesRender
{
public:
  PolygonModesRender() {}
  virtual ~PolygonModesRender() {}

  void SetViewport(int a_width, int a_height);  ///< host only: images, pipeline states and geometry
  void SetLineMode(LiteRS::PolygonMode a_mode); ///< host only: polygon mode of the first pipeline (LINE by default)

  virtual void Render(int a_width, int a_height, uint32_t* a_lines [[size("a_width*a_height")]], uint32_t* a_points [[size("a_width*a_height")]]);

  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]);

protected:

  float4 kernelVS_Color(uint32_t a_vertId, ColorVaryings* a_out) const; ///< returns clip space position
  float4 kernelPS_Color(const ColorVaryings& a_in) const;              ///< returns color
  virtual void kernel2D_ToOutput(int a_width, int a_height, uint32_t* a_lines, uint32_t* a_points); ///< ordinary kernel

  std::vector<float4> m_positions;
  std::vector<float4> m_colors;
  Image2D<float4>     m_lineColor;
  Image2D<float>      m_lineDepth;
  Image2D<float4>     m_pointColor;
  Image2D<float>      m_pointDepth;
  LiteRS::Pipeline    m_linePipe;
  LiteRS::Pipeline    m_pointPipe;
  float               m_timeRender = 0.0f;
};
