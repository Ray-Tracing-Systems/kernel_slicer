#include "test_class.h"

ArrayReduction::ArrayReduction()
{
  for(int k=0;k<N;k++)
  {
    m_sumF[k] = 0.0f;
    m_cntU[k] = 0;
  }
  m_sumC[0] = 10.0f;
  m_sumC[1] = 20.0f;
  m_sumC[2] = 30.0f;
}

void ArrayReduction::Run(const float* a_in, int a_size, float* a_out)
{
  kernel1D_Accum(a_in, a_size);
  kernel1D_CopyOut(a_out, 1);
}

void ArrayReduction::kernel1D_Accum(const float* a_in, int size)
{
  for(int i=0;i<size;i++)
  {
    const float x = a_in[i];
    m_sumF[i % N] += x;
    m_cntU[i % N] += 1u;
    m_sumC[0] += x;
    m_sumC[2] += 2.0f*x;
  }
}

void ArrayReduction::kernel1D_CopyOut(float* a_out, int size)
{
  for(int i=0;i<size;i++)
  {
    for(int k=0;k<N;k++)
    {
      a_out[k]   = m_sumF[k];
      a_out[N+k] = float(m_cntU[k]);
    }
    a_out[2*N+0] = m_sumC[0];
    a_out[2*N+1] = m_sumC[1];
    a_out[2*N+2] = m_sumC[2];
  }
}
