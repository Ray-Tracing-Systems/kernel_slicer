#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
using LiteMath::float2;
using LiteMath::float3;
using LiteMath::float4;
using LiteMath::uint;

// Structs in buffers and in the UBO whose C++ layout with 'CUDA_MATH' ('float2' is aligned by 8 bytes, 'float4' by 16, 'float3' by 4)
// is neither std430 nor scalar layout: struct copies in shaders get padding fields and buffers are declared with scalar layout.
// Without 'CUDA_MATH' all LiteMath types are aligned by 4 bytes and scalar layout is the same as C++ one.

struct Light      // CUDA_MATH: offsets 0/16/32/40, size 64; std430: 0/16/32/48; scalar: 0/4/20/28, size 40
{
  float  intensity;
  float4 color;
  float2 size;
  float3 pos;
};

struct Sample     // CUDA_MATH: offsets 0/8/16/28, size 32: std430 is the same, scalar is not
{
  float  weight;
  float2 uv;
  float3 normal;
  uint   id;
};

struct Record     // nested structs, CUDA_MATH: offsets 0/32/48, size 112
{
  Sample src;
  float  scale;
  Light  light;
};

class StructLayouts
{
public:
  StructLayouts();

  virtual void Process(const Sample* a_in [[size("a_size")]], Record* a_out [[size("a_size")]], uint a_size);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}

protected:
  virtual void kernel1D_Process(const Sample* a_in, Record* a_out, uint a_size);

  std::vector<Light>  m_lights;    // buffer of structs
  std::vector<Record> m_records;   // buffer of nested structs
  Light               m_mainLight; // struct in the UBO
  float2              m_offset;
  float               m_gain;
};
