#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
using LiteMath::float3;
using LiteMath::uint;

// Free functions which are called only from methods of user structures (not from kernels directly)

static inline float  Sqr(float a) { return a*a; }
static inline float3 Normalize3(float3 a) { return a*(1.0f/std::sqrt(Sqr(a.x) + Sqr(a.y) + Sqr(a.z))); }

struct Frame
{
  float3 mZ;
  void   SetFromZ(float3 z) { mZ = Normalize3(z); }            // struct method ==> free function ==> free function
  float  ToLocalZ(float3 a) const { return a.x*mZ.x + a.y*mZ.y + a.z*mZ.z; }
};

struct Bsdf
{
  Frame mFrame;
  float mScale;
  void  Setup(float3 a_normal, float a_scale) { mFrame.SetFromZ(a_normal); mScale = a_scale; } // struct method ==> struct method ==> free function
  float Eval(float3 a_dir) const { return Sqr(mFrame.ToLocalZ(a_dir))*mScale; }
};

class StructCalls
{
public:
  StructCalls() {}
  virtual void Run(uint a_size, float* a_out [[size("a_size")]]);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}
protected:
  virtual void kernel1D_Run(uint a_size, float* a_out);
};
