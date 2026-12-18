#include "test_class.h"

void UBOStructs::kernel1D_Run(uint a_size, float* a_out)
{
  for(uint i = 0; i < a_size; i++)
  {
    const float  t = float(i)/float(a_size);
    const float3 p = m_cam.pos + m_cam.dir*t;
    float res = p.x + 2.0f*p.y + 3.0f*p.z + m_cam.resolution.x/m_cam.resolution.y + m_cam.fov + m_offset.w + m_tint.y + m_bias;
    a_out[i] = (m_mode == uint(kMul)) ? res*m_scale : res + m_scale;
  }
}

void UBOStructs::Run(uint a_size, float* a_out) { kernel1D_Run(a_size, a_out); }
