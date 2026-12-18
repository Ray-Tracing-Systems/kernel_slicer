#pragma once
#include <vector>
#include <cstdint>
#include <cmath>

#include "LiteMath.h"
using LiteMath::float3;
using LiteMath::uint;

// Methods of user structures which are not called from kernels (directly or via other methods) are host-only:
// they must not be copied to shaders, because their code is often not translatable ('reinterpret_cast', 'std::tan', ...)

struct Mat2
{
  Mat2() {}                                                                                       // used: 'Mat2 m;' in a kernel
  Mat2(float a) { for(int i=0; i<4; i++) GetPtr()[i] = a; }                                       // unused in kernels
  const float* GetPtr() const { return reinterpret_cast<const float*>(this); }                    // unused, not translatable
  float*       GetPtr()       { return reinterpret_cast<float*>(this);       }                    // unused, not translatable
  static Mat2  Identity() { Mat2 res(0.0f); res.m00 = 1.0f; res.m11 = 1.0f; return res; }         // unused, static
  float Row0(float x, float y) const { return m00*x + m01*y; }                                    // used only from 'Apply'
  float Row1(float x, float y) const { return m10*x + m11*y; }                                    // used only from 'Apply'
  float Apply(float x, float y) const { return Row0(x, y) + 2.0f*Row1(x, y); }                    // used from a method of 'Cam'
  float m00, m01, m10, m11;
};

struct Cam
{
  void  Setup(float a_fov) { mM = Mat2::Identity(); mM.m01 = std::tan(a_fov); mScale = 2.0f; }  // host only
  float Trace() const;                                                                            // host only, defined in .cpp
  float Eval(float x) const { return mScale*mM.Apply(x, 1.0f - x); }                             // used from a kernel
  Mat2  mM;
  float mScale;
};

class UnusedMethods
{
public:
  UnusedMethods() { m_cam.Setup(0.5f); }
  virtual void Run(uint a_size, float* a_out [[size("a_size")]]);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}
protected:
  virtual void kernel1D_Run(uint a_size, float* a_out);
  Cam   m_cam;
  float m_trace = 0.0f;
};
