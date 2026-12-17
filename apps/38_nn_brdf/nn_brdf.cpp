#include "nn_brdf.h"
#include <cmath>

using LiteMath::dot;
using LiteMath::cross;
using LiteMath::normalize;

static constexpr uint32_t BRDF_BUF_SIZE = (BRDF_HIDDEN > 6) ? BRDF_HIDDEN : 6;

// normal of the sphere of radius 0.9 (orthographic view along -z); z < 0 if the pixel is outside of the sphere
static inline float3 SphereNormal(uint32_t x, uint32_t y, uint32_t a_width, uint32_t a_height)
{
  const float aspect = float(a_width)/float(a_height);
  const float u  = (2.0f*(float(x) + 0.5f)/float(a_width)  - 1.0f)*aspect/0.9f;
  const float v  = (2.0f*(float(y) + 0.5f)/float(a_height) - 1.0f)/0.9f;
  const float r2 = u*u + v*v;
  if(r2 >= 1.0f)
    return float3(0.0f, 0.0f, -1.0f);
  return float3(u, v, std::sqrt(1.0f - r2));
}

static inline float3 LightDir(uint32_t a_id, uint32_t a_count)
{
  const float phi = 6.2831853f*(float(a_id) + 0.5f)/float(a_count);
  return normalize(float3(std::cos(phi), std::sin(phi), 1.0f));
}

// direction in the local frame of the normal (x, y -- tangent plane, z -- normal)
static inline float3 ToLocal(float3 a_dir, float3 a_normal)
{
  const float3 up      = (std::abs(a_normal.y) < 0.999f) ? float3(0.0f, 1.0f, 0.0f) : float3(1.0f, 0.0f, 0.0f);
  const float3 tangent = normalize(cross(up, a_normal));
  const float3 bitan   = cross(a_normal, tangent);
  return float3(dot(a_dir, tangent), dot(a_dir, bitan), dot(a_dir, a_normal));
}

static inline uint32_t PackColor(float3 a_color)
{
  const uint32_t r = uint32_t(255.0f*std::min(std::max(a_color.x, 0.0f), 1.0f));
  const uint32_t g = uint32_t(255.0f*std::min(std::max(a_color.y, 0.0f), 1.0f));
  const uint32_t b = uint32_t(255.0f*std::min(std::max(a_color.z, 0.0f), 1.0f));
  return 0xFF000000 | r | (g << 8) | (b << 16);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////
// The three functions differ only in weights, every one must be in its own kernel (different shader code).
////////////////////////////////////////////////////////////////////////////////////////////////////////////

float3 NeuralBRDF::BRDFInline(float3 a_light, float3 a_view) const
{
  float x[6] = {a_light.x, a_light.y, a_light.z, a_view.x, a_view.y, a_view.z};
  float h0[BRDF_BUF_SIZE];
  float h1[BRDF_BUF_SIZE];
  LiteNN::LinearForward_ReLU(BRDF_W, BRDF_L[0], x,  6,           h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(BRDF_W, BRDF_L[1], h0, BRDF_HIDDEN, h1, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(BRDF_W, BRDF_L[2], h1, BRDF_HIDDEN, h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(BRDF_W, BRDF_L[3], h0, BRDF_HIDDEN, h1, 6);
  LiteNN::LinearForward     (BRDF_W, BRDF_L[4], h1, 6,           h0, 3);
  return float3(h0[0], h0[1], h0[2]);
}

float3 NeuralBRDF::BRDFBufferF32(float3 a_light, float3 a_view) const
{
  float x[6] = {a_light.x, a_light.y, a_light.z, a_view.x, a_view.y, a_view.z};
  float h0[BRDF_BUF_SIZE];
  float h1[BRDF_BUF_SIZE];
  LiteNN::LinearForward_ReLU(m_weightsF32.data(), m_layersF32[0], x,  6,           h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF32.data(), m_layersF32[1], h0, BRDF_HIDDEN, h1, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF32.data(), m_layersF32[2], h1, BRDF_HIDDEN, h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF32.data(), m_layersF32[3], h0, BRDF_HIDDEN, h1, 6);
  LiteNN::LinearForward     (m_weightsF32.data(), m_layersF32[4], h1, 6,           h0, 3);
  return float3(h0[0], h0[1], h0[2]);
}

float3 NeuralBRDF::BRDFBufferF16(float3 a_light, float3 a_view) const
{
  float x[6] = {a_light.x, a_light.y, a_light.z, a_view.x, a_view.y, a_view.z};
  float h0[BRDF_BUF_SIZE];
  float h1[BRDF_BUF_SIZE];
  LiteNN::LinearForward_ReLU(m_weightsF16.data(), m_layersF16[0], x,  6,           h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF16.data(), m_layersF16[1], h0, BRDF_HIDDEN, h1, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF16.data(), m_layersF16[2], h1, BRDF_HIDDEN, h0, BRDF_HIDDEN);
  LiteNN::LinearForward_ReLU(m_weightsF16.data(), m_layersF16[3], h0, BRDF_HIDDEN, h1, 6);
  LiteNN::LinearForward     (m_weightsF16.data(), m_layersF16[4], h1, 6,           h0, 3);
  return float3(h0[0], h0[1], h0[2]);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////

void NeuralBRDF::kernel2D_RenderInline(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 normal = SphereNormal(x, y, a_width, a_height);
      const float3 view   = ToLocal(float3(0.0f, 0.0f, 1.0f), normal);
      float3 color = float3(0.0f, 0.0f, 0.0f);
      for(uint32_t i = 0; i < m_lights && normal.z >= 0.0f; i++)
      {
        const float3 light = LightDir(i, m_lights);
        color += BRDFInline(ToLocal(light, normal), view)*std::max(dot(light, normal), 0.0f);
      }
      a_out[y*a_width + x] = PackColor(color);
    }
  }
}

void NeuralBRDF::kernel2D_RenderBufferF32(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 normal = SphereNormal(x, y, a_width, a_height);
      const float3 view   = ToLocal(float3(0.0f, 0.0f, 1.0f), normal);
      float3 color = float3(0.0f, 0.0f, 0.0f);
      for(uint32_t i = 0; i < m_lights && normal.z >= 0.0f; i++)
      {
        const float3 light = LightDir(i, m_lights);
        color += BRDFBufferF32(ToLocal(light, normal), view)*std::max(dot(light, normal), 0.0f);
      }
      a_out[y*a_width + x] = PackColor(color);
    }
  }
}

void NeuralBRDF::kernel2D_RenderBufferF16(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 normal = SphereNormal(x, y, a_width, a_height);
      const float3 view   = ToLocal(float3(0.0f, 0.0f, 1.0f), normal);
      float3 color = float3(0.0f, 0.0f, 0.0f);
      for(uint32_t i = 0; i < m_lights && normal.z >= 0.0f; i++)
      {
        const float3 light = LightDir(i, m_lights);
        color += BRDFBufferF16(ToLocal(light, normal), view)*std::max(dot(light, normal), 0.0f);
      }
      a_out[y*a_width + x] = PackColor(color);
    }
  }
}

void NeuralBRDF::RenderInline(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderInline(a_out, a_width, a_height);
}

void NeuralBRDF::RenderBufferF32(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderBufferF32(a_out, a_width, a_height);
}

void NeuralBRDF::RenderBufferF16(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderBufferF16(a_out, a_width, a_height);
}
