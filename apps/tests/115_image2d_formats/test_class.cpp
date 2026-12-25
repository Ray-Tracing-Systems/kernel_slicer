#include "test_class.h"

void ImageFormats::Init(int a_width, int a_height)
{
  m_gray.resize(a_width, a_height);

  const int TEX_SIZE = 16;
  std::vector<uint32_t> texels(TEX_SIZE*TEX_SIZE);
  for(int y = 0; y < TEX_SIZE; y++)
    for(int x = 0; x < TEX_SIZE; x++)
    {
      const uint32_t r = uint32_t(x*16), g = uint32_t(y*16), b = uint32_t(((x + y) % 2)*255), a = uint32_t(255 - x*8);
      texels[y*TEX_SIZE + x] = r | (g << 8) | (b << 16) | (a << 24);
    }
  m_rgba = Image2D<uint32_t>(TEX_SIZE, TEX_SIZE, texels.data());

  m_nearest.filter   = Sampler::Filter::NEAREST;
  m_nearest.addressU = Sampler::AddressMode::CLAMP;
  m_nearest.addressV = Sampler::AddressMode::CLAMP;
  m_linear.filter    = Sampler::Filter::LINEAR;
  m_linear.addressU  = Sampler::AddressMode::CLAMP;
  m_linear.addressV  = Sampler::AddressMode::CLAMP;
}

void ImageFormats::Run(int a_width, int a_height, const Image2D<float4>& a_in, Image2D<float4>& a_tinted, float* a_out)
{
  kernel2D_Gray(a_width, a_height, a_in, m_gray);
  kernel2D_Mix(a_width, a_height, a_in, a_out);
  kernel2D_Tint(a_width, a_height, a_tinted);
}

void ImageFormats::kernel2D_Gray(int a_width, int a_height, const Image2D<float4>& a_in, Image2D<float>& a_gray)
{
  for(int y = 0; y < a_height; y++)
  {
    for(int x = 0; x < a_width; x++)
    {
      const float4 color = a_in[int2(x, y)];
      a_gray[int2(x, y)] = dot(color, float4(0.25f, 0.5f, 0.25f, 0.0f));
    }
  }
}

void ImageFormats::kernel2D_Mix(int a_width, int a_height, const Image2D<float4>& a_in, float* a_out)
{
  for(int y = 0; y < a_height; y++)
  {
    for(int x = 0; x < a_width; x++)
    {
      const float2 uv   = float2((float(x) + 0.5f)/float(a_width), (float(y) + 0.5f)/float(a_height));
      const float  gray = m_gray.sample(m_nearest, uv).x;
      const float4 lin  = m_rgba.sample(m_linear, uv*0.75f + float2(0.1f, 0.05f)); // between texels of the small texture
      const float4 orig = a_in[int2(x, y)];
      a_out[y*a_width + x] = gray + 0.25f*(lin.x + 2.0f*lin.y + 3.0f*lin.z + 4.0f*lin.w) + 0.5f*orig.z;
    }
  }
}

void ImageFormats::kernel2D_Tint(int a_width, int a_height, Image2D<float4>& a_out)
{
  for(int y = 0; y < a_height; y++)
  {
    for(int x = 0; x < a_width; x++)
    {
      const float2 uv = float2((float(x) + 0.5f)/float(a_width), (float(y) + 0.5f)/float(a_height));
      const float2 uvT = uv*0.75f + float2(0.1f, 0.05f); // no pixel falls on a texel boundary of the small texture
      a_out[int2(x, y)] = m_rgba.sample(m_nearest, uvT)*0.5f + float4(m_gray.sample(m_nearest, uv).x);
    }
  }
}
