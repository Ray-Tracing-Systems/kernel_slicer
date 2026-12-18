#include "test_class.h"

float Cam::Trace() const { return mM.GetPtr()[0] + mM.GetPtr()[3]; }

void UnusedMethods::kernel1D_Run(uint a_size, float* a_out)
{
  for(uint i=0;i<a_size;i++)
  {
    const float u = float(i)/float(a_size);
    Mat2 m;
    m.m00 = u; m.m01 = 1.0f; m.m10 = 0.5f; m.m11 = u*u;
    a_out[i] = m_cam.Eval(u) + m.Apply(u, 0.25f);
  }
}

void UnusedMethods::Run(uint a_size, float* a_out) { m_trace = m_cam.Trace(); kernel1D_Run(a_size, a_out); }
