#pragma once
#include <vector>
#include <cstdint>
#include <cstddef>

#include "LiteMath.h"
using LiteMath::float3;
using LiteMath::uint;

// Optional output pointers: a pointer parameter which is checked against null in the function body.
// In shaders it becomes 'inout T p, bool p_isValid', null checks use 'p_isValid', null arguments are replaced with a dummy variable.

static inline float3 SampleDir(float a_u, float* oPdf)                // 'if(p)'
{
  const float3 res = float3(a_u, 1.0f - a_u, 0.25f);
  if(oPdf)
    *oPdf = a_u * 0.5f + 0.125f;
  return res;
}

static inline float PdfDiffuse(float a_cos, float* oDirectPdf = NULL, float* oReversePdf = NULL) // 'p != NULL', 'p == nullptr'
{
  if(oDirectPdf != NULL)
    *oDirectPdf += 0.5f*a_cos;
  if(nullptr == oReversePdf)
    return 1.0f;
  *oReversePdf += 0.25f*a_cos;
  return 2.0f;
}

struct Bsdf
{
  float mProb;
  uint  mEvent;

  float3 Evaluate(float3 a_dir, float& oCos, float* oDirectPdfW = NULL, float* oReversePdfW = NULL) const
  {
    oCos = a_dir.x;
    if(oDirectPdfW)  *oDirectPdfW  = mProb;
    if(oReversePdfW) *oReversePdfW = 2.0f*mProb;
    if(oDirectPdfW || oReversePdfW)
    {
      const float t = mProb*mProb;
      if(oDirectPdfW) *oDirectPdfW += t;
    }
    const float k = PdfDiffuse(a_dir.y, oDirectPdfW, oReversePdfW); // forwarding of optional pointers
    return a_dir*(mProb*k);
  }

  float Sample(float a_u, uint* oEvent = NULL) const                  // '!p', pointer to uint
  {
    if(!oEvent)
      return a_u;
    *oEvent = mEvent + uint(a_u*4.0f);
    return 2.0f*a_u;
  }
};

struct BsdfHolder                                                     // only forwards optional pointers without checking them
{
  Bsdf mBsdf;
  float3 Evaluate(float3 a_dir, float& oCos, float* oDirectPdfW = NULL, float* oReversePdfW = NULL) const
  {
    return mBsdf.Evaluate(a_dir, oCos, oDirectPdfW, oReversePdfW);
  }
};

class OptionalOut
{
public:
  OptionalOut() {}
  virtual void Run(uint a_size, float* a_out [[size("a_size*9")]]);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}
protected:
  virtual void kernel1D_Run(uint a_size, float* a_out);
  float Weight(float a_x, float* oSquare = nullptr) const;            // member function of the main class
  float m_scale = 3.0f;
};
