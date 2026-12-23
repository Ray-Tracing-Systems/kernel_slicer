#define _WIN32 1
#define KERNEL_SLICER 
////////////////////////////////////////////////////
//// input file: D:\kernel_slicer\apps\tests\103_gp_flat_varyings\test_class.cpp
////////////////////////////////////////////////////
#include "test_class.h"

#include <chrono>
#include <cmath>
#include <string>

static constexpr int GRID = 8; // GRID x GRID quads, (GRID+1)^2 shared vertices

void FlatRender::SetViewport(int a_width, int a_height)
{
  m_positions.clear();
  m_indices.clear();
  for(int j = 0; j <= GRID; j++)
    for(int i = 0; i <= GRID; i++)
      m_positions.push_back(float4(-0.9f + 1.8f*float(i)/float(GRID), -0.9f + 1.8f*float(j)/float(GRID), 0.5f - 0.12f*float(i), 1.0f)); // i > 4: z < 0, triangles are clipped by near plane

  // two triangles per quad; the first vertex of a triangle differs from quad to quad
  //
  for(int j = 0; j < GRID; j++)
  {
    for(int i = 0; i < GRID; i++)
    {
      const uint32_t v00 = uint32_t(j*(GRID + 1) + i), v10 = v00 + 1, v01 = v00 + uint32_t(GRID + 1), v11 = v01 + 1;
      if((i + j) % 2 == 0)
      {
        m_indices.insert(m_indices.end(), {v00, v10, v11});
        m_indices.insert(m_indices.end(), {v00, v11, v01});
      }
      else
      {
        m_indices.insert(m_indices.end(), {v11, v01, v00});
        m_indices.insert(m_indices.end(), {v10, v11, v00});
      }
    }
  }

  m_color.resize(a_width, a_height);
  m_depth.resize(a_width, a_height);
  m_pipeline.SetColorTarget(m_color);
  m_pipeline.SetDepthTarget(m_depth);
  m_pipeline.SetViewport(0, 0, a_width, a_height);
  m_pipeline.cullMode   = LiteRS::CullMode::NONE;
  m_pipeline.clearColor = float4(0.1f, 0.1f, 0.15f, 1.0f);
}

void FlatRender::Render(int a_width, int a_height, float a_angle, uint32_t* a_out)
{
  auto start = std::chrono::high_resolution_clock::now();
  LiteRS::Clear(m_pipeline);
  LiteRS::DrawIndexedTriangles(m_pipeline, this, &FlatRender::kernelVS_Grid, &FlatRender::kernelPS_Grid, m_indices.data(), uint32_t(m_indices.size()), a_angle);
  kernel2D_ToOutput(a_width, a_height, a_out);
  m_timeRender = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::high_resolution_clock::now() - start).count()/1000.f;
}

float4 FlatRender::kernelVS_Grid(uint32_t a_vertId, float a_angle, GridVaryings* a_out, GridFlat* a_flat) const
{
  const float4 p = m_positions[a_vertId];
  const int    i = int(a_vertId) % (GRID + 1);
  const int    j = int(a_vertId) / (GRID + 1);
  a_out->color    = float4(float(i)/float(GRID), float(j)/float(GRID), 0.5f, 1.0f);
  a_out->shade    = 0.5f + 0.5f*std::cos(a_angle + float(a_vertId));
  a_flat->firstId = a_vertId;
  a_flat->cell    = int2(i - GRID/2, j - GRID/2);                                  // negative values
  a_flat->bits    = uint4(0x80000001u + a_vertId, 0x7FFFFFFFu - a_vertId, a_vertId*16777619u, 0xFFFFFFFFu);
  a_flat->tint    = float((i + 2*j) % 5)*0.25f;
  return float4(p.x, p.y, p.z, 1.0f);
}

float4 FlatRender::kernelPS_Grid(const GridVaryings& a_in, const GridFlat& a_flat) const
{
  // not interpolated data give a constant color for a triangle; with interpolation the triangle would have a gradient
  //
  const uint32_t h = a_flat.firstId*2654435761u ^ (a_flat.bits.x ^ a_flat.bits.y ^ a_flat.bits.z ^ a_flat.bits.w);
  const float    r = float(h & 255u)/255.0f;
  const float    g = float(uint32_t(a_flat.cell.x + 8)*16u)/255.0f;
  const float    b = float(uint32_t(a_flat.cell.y + 8)*16u)/255.0f;
  return float4(0.6f*r + 0.4f*a_in.color.x*a_in.shade, 0.6f*g + 0.4f*a_in.color.y, 0.6f*b + 0.4f*a_flat.tint, 1.0f);
}

static inline uint32_t PackRGB8(float4 a_color) // R in the lowest byte
{
  const uint32_t r = uint32_t(clamp(a_color.x, 0.0f, 1.0f)*255.0f + 0.5f);
  const uint32_t g = uint32_t(clamp(a_color.y, 0.0f, 1.0f)*255.0f + 0.5f);
  const uint32_t b = uint32_t(clamp(a_color.z, 0.0f, 1.0f)*255.0f + 0.5f);
  return r | (g << 8) | (b << 16);
}

void FlatRender::kernel2D_ToOutput(int a_width, int a_height, uint32_t* a_out)
{
  #pragma omp parallel for
  for(int y = 0; y < a_height; y++)
  {
    for(int x = 0; x < a_width; x++)
      a_out[y*a_width + x] = PackRGB8(m_color[int2(x, y)]);
  }
}

void FlatRender::GetExecutionTime(const char* a_funcName, float a_out[4])
{
  a_out[0] = a_out[1] = a_out[2] = a_out[3] = 0.0f;
  if(std::string(a_funcName) == "Render")
    a_out[0] = m_timeRender;
}
