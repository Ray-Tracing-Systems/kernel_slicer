#pragma once
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cassert>

#include "LiteMath.h"
using LiteMath::float4;
using LiteMath::uint;

// (1) IPV kernels are defined in a header, not in the main source file: source locations of headers are different
//     in ASTs of different passes, so code of the loop, of the code before the loop and of the code after it
//     must be taken from the same file and offsets;
// (2) reduction of float4 member with 'LiteMath::min' and 'LiteMath::max';
// (3) config 'defines' are visible in shaders, so '#ifndef KERNEL_SLICER' blocks inside kernels are disabled there;
// (4) 'printf' in host code.

class HeaderKernels
{
public:
  HeaderKernels() {}

  virtual void Run(uint a_size, float* a_out [[size("a_size")]], float* a_box [[size("8")]])
  {
    kernel1D_Fill(a_size, a_out);
    kernel1D_Box(a_size, a_out);
    kernel1D_StoreBox(8, a_box);
  }

  void PrintInfo() const { printf("HeaderKernels: scale = %f\n", m_scale); } // host only

  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}

protected:

  virtual void kernel1D_Fill(uint a_size, float* a_out)
  {
    const float scale = m_scale*2.0f; // the code before the loop
    for(uint i = 0; i < a_size; i++)
    {
      const float x = float(i)*scale;
      #ifndef KERNEL_SLICER
      assert(x >= 0.0f);              // host-only check: 'assert' does not exist in shaders
      #endif
      a_out[i] = x*x - 3.0f*x + 1.0f;
    }
  }

  virtual void kernel1D_Box(uint a_size, const float* a_in)
  {
    m_boxMin = float4(+1e30f);
    m_boxMax = float4(-1e30f);
    for(uint i = 0; i < a_size; i++)
    {
      const float  v = a_in[i];
      const float4 p = float4(v, -v, v*0.5f, float(i));
      m_boxMin = LiteMath::min(m_boxMin, p);
      m_boxMax = LiteMath::max(m_boxMax, p);
    }
  }

  virtual void kernel1D_StoreBox(uint a_size, float* a_box)
  {
    for(uint i = 0; i < a_size; i++)
      a_box[i] = (i < 4) ? m_boxMin[i] : m_boxMax[i-4];
  }

  float  m_scale = 0.01f;
  float4 m_boxMin;
  float4 m_boxMax;
};
