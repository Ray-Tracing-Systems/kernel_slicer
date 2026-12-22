#include "test_class.h"

#include <chrono>
#include <cmath>
#include <string>

void PolygonModesRender::SetViewport(int a_width, int a_height)
{
  // vertices in pixels of a 256x256 image, away from pixel centers and edges: points and line ends hit exactly one pixel;
  // the last triangle has the opposite winding and is culled by the line pipeline
  const float tris[4][3][2] = { { { 20.3f,  30.3f}, { 60.7f, 110.2f}, {120.3f,  40.6f} },
                                { {140.3f,  20.7f}, {150.2f, 120.4f}, {230.6f,  60.3f} },
                                { { 30.6f, 150.3f}, { 20.2f, 220.6f}, {110.3f, 240.7f} },
                                { {150.4f, 150.3f}, {235.3f, 170.2f}, {170.7f, 235.6f} } };
  const float4 colors[4] = { float4(1.0f, 0.0f, 0.0f, 1.0f), float4(0.0f, 1.0f, 0.0f, 1.0f),
                             float4(0.0f, 0.0f, 1.0f, 1.0f), float4(1.0f, 1.0f, 0.0f, 1.0f) };
  m_positions.resize(12);
  m_colors.resize(12);
  for(int t = 0; t < 4; t++)
  {
    for(int v = 0; v < 3; v++)
    {
      const float x = tris[t][v][0]/256.0f;
      const float y = tris[t][v][1]/256.0f;
      m_positions[t*3 + v] = float4(2.0f*x - 1.0f, 2.0f*y - 1.0f, 0.5f, 1.0f);
      m_colors   [t*3 + v] = colors[t];
    }
  }

  m_lineColor.resize (a_width, a_height, LiteImage::Layout::TILED4x4);
  m_lineDepth.resize (a_width, a_height, LiteImage::Layout::TILED4x4);
  m_pointColor.resize(a_width, a_height, LiteImage::Layout::TILED4x4);
  m_pointDepth.resize(a_width, a_height, LiteImage::Layout::TILED4x4);

  m_linePipe.SetColorTarget(m_lineColor);
  m_linePipe.SetDepthTarget(m_lineDepth);
  m_linePipe.SetViewport(0, 0, a_width, a_height);
  m_linePipe.polygonMode = LiteRS::PolygonMode::LINE;
  m_linePipe.cullMode    = LiteRS::CullMode::BACK;
  m_linePipe.depthTest   = true;
  m_linePipe.clearColor  = float4(0.0f, 0.0f, 0.0f, 1.0f);

  m_pointPipe.SetColorTarget(m_pointColor);
  m_pointPipe.SetDepthTarget(m_pointDepth);
  m_pointPipe.SetViewport(0, 0, a_width, a_height);
  m_pointPipe.polygonMode = LiteRS::PolygonMode::POINT;
  m_pointPipe.cullMode    = LiteRS::CullMode::NONE;
  m_pointPipe.depthTest   = true;
  m_pointPipe.clearColor  = float4(0.0f, 0.0f, 0.0f, 1.0f);
}

void PolygonModesRender::SetLineMode(LiteRS::PolygonMode a_mode)
{
  m_linePipe.polygonMode = a_mode;
}

void PolygonModesRender::Render(int a_width, int a_height, uint32_t* a_lines, uint32_t* a_points)
{
  auto start = std::chrono::high_resolution_clock::now();

  LiteRS::Clear(m_linePipe);
  LiteRS::Clear(m_pointPipe);
  LiteRS::DrawTriangles(m_linePipe,  this, &PolygonModesRender::kernelVS_Color, &PolygonModesRender::kernelPS_Color, 12);
  LiteRS::DrawTriangles(m_pointPipe, this, &PolygonModesRender::kernelVS_Color, &PolygonModesRender::kernelPS_Color, 12);
  kernel2D_ToOutput(a_width, a_height, a_lines, a_points);

  m_timeRender = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start).count()/1000.f;
}

float4 PolygonModesRender::kernelVS_Color(uint32_t a_vertId, ColorVaryings* a_out) const
{
  a_out->color = m_colors[a_vertId];
  return m_positions[a_vertId];
}

float4 PolygonModesRender::kernelPS_Color(const ColorVaryings& a_in) const
{
  return a_in.color;
}

static inline uint32_t PackRGB8(float4 a_color) // R in the lowest byte
{
  const uint32_t r = uint32_t(clamp(a_color.x, 0.0f, 1.0f)*255.0f + 0.5f);
  const uint32_t g = uint32_t(clamp(a_color.y, 0.0f, 1.0f)*255.0f + 0.5f);
  const uint32_t b = uint32_t(clamp(a_color.z, 0.0f, 1.0f)*255.0f + 0.5f);
  return r | (g << 8) | (b << 16);
}

void PolygonModesRender::kernel2D_ToOutput(int a_width, int a_height, uint32_t* a_lines, uint32_t* a_points)
{
  #pragma omp parallel for
  for(int y = 0; y < a_height; y++)
  {
    for(int x = 0; x < a_width; x++)
    {
      a_lines [y*a_width + x] = PackRGB8(m_lineColor [int2(x, y)]);
      a_points[y*a_width + x] = PackRGB8(m_pointColor[int2(x, y)]);
    }
  }
}

void PolygonModesRender::GetExecutionTime(const char* a_funcName, float a_out[4])
{
  a_out[0] = a_out[1] = a_out[2] = a_out[3] = 0.0f;
  if(std::string(a_funcName) == "Render")
    a_out[0] = m_timeRender;
}
