#include "test_class.h"

void StructCalls::kernel1D_Run(uint a_size, float* a_out)
{
  for(uint i=0;i<a_size;i++)
  {
    const float u = float(i)/float(a_size);
    Bsdf b;
    b.Setup(float3(u, 1.0f, 2.0f - u), 0.5f + u);
    a_out[i] = b.Eval(float3(1.0f, u, 0.25f));
  }
}

void StructCalls::Run(uint a_size, float* a_out) { kernel1D_Run(a_size, a_out); }
