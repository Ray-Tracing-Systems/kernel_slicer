#include "test_class.h"

float OptionalOut::Weight(float a_x, float* oSquare) const
{
  if(oSquare != nullptr)
    *oSquare = a_x*a_x*m_scale;
  return a_x*m_scale;
}

void OptionalOut::kernel1D_Run(uint a_size, float* a_out)
{
  for(uint i=0;i<a_size;i++)
  {
    const float u = float(i)/float(a_size);
    float pdf = 0.0f;                                                  // zero value must not disable the output
    const float3 d  = SampleDir(u, &pdf);
    const float3 d2 = SampleDir(0.5f*u, NULL);

    Bsdf b;
    b.mProb  = 0.25f + 0.5f*u;
    b.mEvent = i % 3;
    float cosT = 0.0f, pdfDir = 0.0f, pdfRev = 0.0f, pdfDir2 = 0.0f;
    const float3 e1 = b.Evaluate(d, cosT, &pdfDir, &pdfRev);
    const float3 e2 = b.Evaluate(d2, cosT, &pdfDir2);
    const float3 e3 = b.Evaluate(d2, cosT);

    uint event = 0;
    const float s1 = b.Sample(u, &event);
    const float s2 = b.Sample(u);

    float square = 0.0f;
    const float w1 = Weight(u, &square);
    const float w2 = Weight(u);

    a_out[i*9+0] = pdf + d.x + d2.y;
    a_out[i*9+1] = e1.x + e1.y + e1.z + cosT;
    a_out[i*9+2] = pdfDir;
    a_out[i*9+3] = pdfRev;
    a_out[i*9+4] = e2.x + e3.y + pdfDir2;
    a_out[i*9+5] = s1 + s2 + float(event);
    a_out[i*9+6] = w1 + w2;
    a_out[i*9+7] = square;

    BsdfHolder h;
    h.mBsdf = b;
    float pdfDir3 = 0.0f;
    const float3 e4 = h.Evaluate(d, cosT, &pdfDir3);
    const float3 e5 = h.Evaluate(d2, cosT);
    a_out[i*9+8] = e4.x + e5.z + pdfDir3;
  }
}

void OptionalOut::Run(uint a_size, float* a_out) { kernel1D_Run(a_size, a_out); }
