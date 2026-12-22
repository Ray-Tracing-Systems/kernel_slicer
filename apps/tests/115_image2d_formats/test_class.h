#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
#include "Image2d.h"

using LiteMath::float4;
using LiteMath::float2;
using LiteMath::int2;
using LiteMath::dot;
using LiteImage::Image2D;
using LiteImage::Sampler;

// images of different formats: Image2D<float> written by a kernel and read with 'sample', Image2D<uint32_t> (RGBA8) read
// with two samplers (nearest and linear), an input image and an output image (read back) as arguments of the control function
class ImageFormats
{
public:
  ImageFormats(){}

  void Init(int a_width, int a_height);

  virtual void Run(int a_width, int a_height, const Image2D<float4>& a_in, Image2D<float4>& a_tinted, float* a_out [[size("a_width*a_height")]]);

  virtual void CommitDeviceData() {}                                       // will be overriden in generated class
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {} // will be overriden in generated class

protected:
  virtual void kernel2D_Gray(int a_width, int a_height, const Image2D<float4>& a_in, Image2D<float>& a_gray);
  virtual void kernel2D_Mix (int a_width, int a_height, const Image2D<float4>& a_in, float* a_out);
  virtual void kernel2D_Tint(int a_width, int a_height, Image2D<float4>& a_out);

  Image2D<float>    m_gray;
  Image2D<uint32_t> m_rgba;
  Sampler           m_nearest;
  Sampler           m_linear;
};
