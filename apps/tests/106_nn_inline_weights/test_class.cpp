#include "test_class.h"

float4 NNVariants::EvalInlineTable(float3 a_pos, float3 a_dir) const
{
  float buf0[NN_MAX_DIM];
  float buf1[NN_MAX_DIM];
  buf0[0] = a_pos.x; buf0[1] = a_pos.y; buf0[2] = a_pos.z;
  buf0[3] = a_dir.x; buf0[4] = a_dir.y; buf0[5] = a_dir.z;

  LiteNN::LinearForward_ReLU(NN_W, NN_L[0], buf0, 6,  buf1, 32);
  LiteNN::LinearForward_ReLU(NN_W, NN_L[1], buf1, 32, buf0, 16);
  LiteNN::LinearForward     (NN_W, NN_L[2], buf0, 16, buf1, 4);

  return float4(buf1[0], buf1[1], buf1[2], buf1[3]);
}

float4 NNVariants::EvalInlineOffsets(float3 a_pos, float3 a_dir) const
{
  float buf0[NN_MAX_DIM];
  float buf1[NN_MAX_DIM];
  buf0[0] = a_pos.x; buf0[1] = a_pos.y; buf0[2] = a_pos.z;
  buf0[3] = a_dir.x; buf0[4] = a_dir.y; buf0[5] = a_dir.z;

  LiteNN::LinearForward_ReLU(NN_W, NN_L[0].matOffs, NN_L[0].biasOffs, buf0, 6,  buf1, 32);
  LiteNN::LinearForward_ReLU(NN_W, NN_L[1].matOffs, NN_L[1].biasOffs, buf1, 32, buf0, 16);
  LiteNN::LinearForward     (NN_W, NN_L[2].matOffs, NN_L[2].biasOffs, buf0, 16, buf1, 4);

  return float4(buf1[0], buf1[1], buf1[2], buf1[3]);
}

float4 NNVariants::EvalBufferFloat(float3 a_pos, float3 a_dir) const
{
  float buf0[NN_MAX_DIM];
  float buf1[NN_MAX_DIM];
  buf0[0] = a_pos.x; buf0[1] = a_pos.y; buf0[2] = a_pos.z;
  buf0[3] = a_dir.x; buf0[4] = a_dir.y; buf0[5] = a_dir.z;

  LiteNN::LinearForward_ReLU(m_weightsF.data(), m_layersF[0].matOffs, m_layersF[0].biasOffs, buf0, 6,  buf1, 32);
  LiteNN::LinearForward_ReLU(m_weightsF.data(), m_layersF[1].matOffs, m_layersF[1].biasOffs, buf1, 32, buf0, 16);
  LiteNN::LinearForward     (m_weightsF.data(), m_layersF[2].matOffs, m_layersF[2].biasOffs, buf0, 16, buf1, 4);

  return float4(buf1[0], buf1[1], buf1[2], buf1[3]);
}

float4 NNVariants::EvalBufferHalf(float3 a_pos, float3 a_dir) const
{
  float buf0[NN_MAX_DIM];
  float buf1[NN_MAX_DIM];
  buf0[0] = a_pos.x; buf0[1] = a_pos.y; buf0[2] = a_pos.z;
  buf0[3] = a_dir.x; buf0[4] = a_dir.y; buf0[5] = a_dir.z;

  LiteNN::LinearForward_ReLU(m_weightsH.data(), m_layersH[0], buf0, 6,  buf1, 32);
  LiteNN::LinearForward_ReLU(m_weightsH.data(), m_layersH[1], buf1, 32, buf0, 16);
  LiteNN::LinearForward     (m_weightsH.data(), m_layersH[2], buf0, 16, buf1, 4);

  return float4(buf1[0], buf1[1], buf1[2], buf1[3]);
}

void NNVariants::kernel1D_Eval(const float* a_in, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    const float3 pos = float3(a_in[i*6+0], a_in[i*6+1], a_in[i*6+2]);
    const float3 dir = float3(a_in[i*6+3], a_in[i*6+4], a_in[i*6+5]);
    a_out[i*NN_VARIANTS + 0] = EvalInlineTable(pos, dir);
    a_out[i*NN_VARIANTS + 1] = EvalInlineOffsets(pos, dir);
    a_out[i*NN_VARIANTS + 2] = EvalBufferFloat(pos, dir);
    a_out[i*NN_VARIANTS + 3] = EvalBufferHalf(pos, dir);
  }
}

void NNVariants::Run(const float* a_in, float4* a_out, uint32_t a_size)
{
  kernel1D_Eval(a_in, a_out, a_size);
}
