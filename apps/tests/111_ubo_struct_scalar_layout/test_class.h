#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
using LiteMath::float2;
using LiteMath::float3;
using LiteMath::float4;
using LiteMath::uint;

// (1) POD struct members of the class with 'float3' and 'float2' fields ('Camera m_cam'): std430 layout of the struct
//     differs from C++, scalar layout is the same, so UBO is declared with scalar layout in Slang shaders;
// (2) constructor with a parameter of a type nested in the class: 'Create...()' is declared outside of the class.

struct Camera
{
  float3 pos;
  float3 dir;
  float2 resolution;
  float  fov;
};

class UBOStructs
{
public:
  enum Mode { kAdd = 0, kMul = 1 };

  UBOStructs(Mode a_mode, float a_scale) : m_mode(uint(a_mode)), m_scale(a_scale)
  {
    m_cam.pos        = float3(1.0f, 2.0f, 3.0f);
    m_cam.dir        = float3(0.5f, -1.0f, 0.25f);
    m_cam.resolution = float2(640.0f, 480.0f);
    m_cam.fov        = 0.75f;
    m_offset         = float4(0.1f, 0.2f, 0.3f, 0.4f);
    m_tint           = float3(0.7f, 0.8f, 0.9f);
    m_bias           = 0.125f;
  }

  virtual void Run(uint a_size, float* a_out [[size("a_size")]]);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}
protected:
  virtual void kernel1D_Run(uint a_size, float* a_out);
  float  m_scale;
  Camera m_cam;
  uint   m_mode;
  float4 m_offset;
  float3 m_tint; // 3-component vector in the scalar layout UBO
  float  m_bias;
};
