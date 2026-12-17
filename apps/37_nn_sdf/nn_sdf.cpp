#include "nn_sdf.h"
#include <cmath>

using LiteMath::dot;
using LiteMath::normalize;

static constexpr float SDF_CAMERA_DIST = 2.5f;
static constexpr float SDF_NORMAL_EPS  = 1e-2f;

static inline float3 CameraRayDir(uint32_t x, uint32_t y, uint32_t a_width, uint32_t a_height)
{
  const float tanHalfFov = 0.5f;
  const float aspect     = float(a_width)/float(a_height);
  const float u = (2.0f*(float(x) + 0.5f)/float(a_width)  - 1.0f)*aspect*tanHalfFov;
  const float v = (2.0f*(float(y) + 0.5f)/float(a_height) - 1.0f)*tanHalfFov;
  return normalize(float3(u, v, -1.0f));
}

// [tNear, tFar] of the ray inside the unit sphere (the network is trained inside it); tNear > tFar if the ray misses it
static inline float2 UnitSphereChord(float3 a_pos, float3 a_dir)
{
  const float b    = dot(a_pos, a_dir);
  const float c    = dot(a_pos, a_pos) - 1.0f;
  const float disc = b*b - c;
  if(disc < 0.0f)
    return float2(1.0f, 0.0f);
  const float s = std::sqrt(disc);
  return float2(-b - s, -b + s);
}

// offsets of points for the normal by forward differences: p, p + eps*x, p + eps*y, p + eps*z
static inline float3 NormalOffset(uint32_t k)
{
  if(k == 1) return float3(SDF_NORMAL_EPS, 0.0f, 0.0f);
  if(k == 2) return float3(0.0f, SDF_NORMAL_EPS, 0.0f);
  if(k == 3) return float3(0.0f, 0.0f, SDF_NORMAL_EPS);
  return float3(0.0f, 0.0f, 0.0f);
}

static inline uint32_t ShadeSDF(float a_tHit, float3 a_grad)
{
  float3 color = float3(1.0f, 1.0f, 1.0f);
  if(a_tHit > 0.0f)
  {
    const float3 n       = normalize(a_grad);
    const float3 light   = normalize(float3(-1.0f, 1.0f, 1.0f));
    const float  diffuse = std::max(dot(n, light), 0.0f);
    color = float3(0.10f, 0.10f, 0.12f) + diffuse*float3(0.80f, 0.75f, 0.70f);
  }
  const uint32_t r = uint32_t(255.0f*std::min(color.x, 1.0f));
  const uint32_t g = uint32_t(255.0f*std::min(color.y, 1.0f));
  const uint32_t b = uint32_t(255.0f*std::min(color.z, 1.0f));
  return 0xFF000000 | r | (g << 8) | (b << 16);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////
// SIREN: h0 = sin(W0*p + b0), h1 = sin(W1*h0 + b1) + h0, h2 = sin(W2*h1 + b2)/1.4 + h1, d = W3*h2 + b3
// The three functions differ only in weights, every one must be in its own kernel (different shader code).
////////////////////////////////////////////////////////////////////////////////////////////////////////////

float NeuralSDF::SDFInline(float3 a_pos) const
{
  float x[3] = {a_pos.x, a_pos.y, a_pos.z};
  float z[SDF_HIDDEN];
  float h0[SDF_HIDDEN];
  float h1[SDF_HIDDEN];

  LiteNN::LinearForward(SDF_W, SDF_L[0], x, 3, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i]);
  LiteNN::LinearForward(SDF_W, SDF_L[1], h0, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h1[i] = std::sin(z[i]) + h0[i];
  LiteNN::LinearForward(SDF_W, SDF_L[2], h1, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i])/1.4f + h1[i];
  LiteNN::LinearForward(SDF_W, SDF_L[3], h0, SDF_HIDDEN, z, 1);
  return z[0];
}

float NeuralSDF::SDFBufferF32(float3 a_pos) const
{
  float x[3] = {a_pos.x, a_pos.y, a_pos.z};
  float z[SDF_HIDDEN];
  float h0[SDF_HIDDEN];
  float h1[SDF_HIDDEN];

  LiteNN::LinearForward(m_weightsF32.data(), m_layersF32[0], x, 3, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i]);
  LiteNN::LinearForward(m_weightsF32.data(), m_layersF32[1], h0, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h1[i] = std::sin(z[i]) + h0[i];
  LiteNN::LinearForward(m_weightsF32.data(), m_layersF32[2], h1, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i])/1.4f + h1[i];
  LiteNN::LinearForward(m_weightsF32.data(), m_layersF32[3], h0, SDF_HIDDEN, z, 1);
  return z[0];
}

float NeuralSDF::SDFBufferF16(float3 a_pos) const
{
  float x[3] = {a_pos.x, a_pos.y, a_pos.z};
  float z[SDF_HIDDEN];
  float h0[SDF_HIDDEN];
  float h1[SDF_HIDDEN];

  LiteNN::LinearForward(m_weightsF16.data(), m_layersF16[0], x, 3, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i]);
  LiteNN::LinearForward(m_weightsF16.data(), m_layersF16[1], h0, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h1[i] = std::sin(z[i]) + h0[i];
  LiteNN::LinearForward(m_weightsF16.data(), m_layersF16[2], h1, SDF_HIDDEN, z, SDF_HIDDEN);
  for(uint32_t i = 0; i < SDF_HIDDEN; i++)
    h0[i] = std::sin(z[i])/1.4f + h1[i];
  LiteNN::LinearForward(m_weightsF16.data(), m_layersF16[3], h0, SDF_HIDDEN, z, 1);
  return z[0];
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Ray marching with a fixed number of steps inside the bounding sphere: the surface is the first change of sign.
// Each kernel has one call of the network in the march and one for the normal (inlined networks are large).
////////////////////////////////////////////////////////////////////////////////////////////////////////////

void NeuralSDF::kernel2D_RenderInline(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 rayPos  = float3(0.0f, 0.0f, SDF_CAMERA_DIST);
      const float3 rayDir  = CameraRayDir(x, y, a_width, a_height);
      const float2 tMinMax = UnitSphereChord(rayPos, rayDir);
      const float  dt      = (tMinMax.y - tMinMax.x)/float(m_steps);
      float tHit = -1.0f;
      float prev = 1.0f;
      for(uint32_t i = 0; i <= m_steps && tMinMax.x < tMinMax.y; i++)
      {
        const float t = tMinMax.x + float(i)*dt;
        const float d = SDFInline(rayPos + t*rayDir);
        if(tHit < 0.0f && d <= 0.0f)
          tHit = (i == 0) ? t : t - dt*d/(d - prev);
        prev = d;
      }
      float dist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for(uint32_t k = 0; k < 4 && tHit > 0.0f; k++)
        dist[k] = SDFInline(rayPos + tHit*rayDir + NormalOffset(k));
      a_out[y*a_width + x] = ShadeSDF(tHit, float3(dist[1] - dist[0], dist[2] - dist[0], dist[3] - dist[0]));
    }
  }
}

void NeuralSDF::kernel2D_RenderBufferF32(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 rayPos  = float3(0.0f, 0.0f, SDF_CAMERA_DIST);
      const float3 rayDir  = CameraRayDir(x, y, a_width, a_height);
      const float2 tMinMax = UnitSphereChord(rayPos, rayDir);
      const float  dt      = (tMinMax.y - tMinMax.x)/float(m_steps);
      float tHit = -1.0f;
      float prev = 1.0f;
      for(uint32_t i = 0; i <= m_steps && tMinMax.x < tMinMax.y; i++)
      {
        const float t = tMinMax.x + float(i)*dt;
        const float d = SDFBufferF32(rayPos + t*rayDir);
        if(tHit < 0.0f && d <= 0.0f)
          tHit = (i == 0) ? t : t - dt*d/(d - prev);
        prev = d;
      }
      float dist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for(uint32_t k = 0; k < 4 && tHit > 0.0f; k++)
        dist[k] = SDFBufferF32(rayPos + tHit*rayDir + NormalOffset(k));
      a_out[y*a_width + x] = ShadeSDF(tHit, float3(dist[1] - dist[0], dist[2] - dist[0], dist[3] - dist[0]));
    }
  }
}

void NeuralSDF::kernel2D_RenderBufferF16(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  #pragma omp parallel for
  for(uint32_t y = 0; y < a_height; y++)
  {
    for(uint32_t x = 0; x < a_width; x++)
    {
      const float3 rayPos  = float3(0.0f, 0.0f, SDF_CAMERA_DIST);
      const float3 rayDir  = CameraRayDir(x, y, a_width, a_height);
      const float2 tMinMax = UnitSphereChord(rayPos, rayDir);
      const float  dt      = (tMinMax.y - tMinMax.x)/float(m_steps);
      float tHit = -1.0f;
      float prev = 1.0f;
      for(uint32_t i = 0; i <= m_steps && tMinMax.x < tMinMax.y; i++)
      {
        const float t = tMinMax.x + float(i)*dt;
        const float d = SDFBufferF16(rayPos + t*rayDir);
        if(tHit < 0.0f && d <= 0.0f)
          tHit = (i == 0) ? t : t - dt*d/(d - prev);
        prev = d;
      }
      float dist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for(uint32_t k = 0; k < 4 && tHit > 0.0f; k++)
        dist[k] = SDFBufferF16(rayPos + tHit*rayDir + NormalOffset(k));
      a_out[y*a_width + x] = ShadeSDF(tHit, float3(dist[1] - dist[0], dist[2] - dist[0], dist[3] - dist[0]));
    }
  }
}

void NeuralSDF::RenderInline(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderInline(a_out, a_width, a_height);
}

void NeuralSDF::RenderBufferF32(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderBufferF32(a_out, a_width, a_height);
}

void NeuralSDF::RenderBufferF16(uint32_t* a_out, uint32_t a_width, uint32_t a_height)
{
  kernel2D_RenderBufferF16(a_out, a_width, a_height);
}
