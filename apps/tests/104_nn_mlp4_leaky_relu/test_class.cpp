#include "test_class.h"

float4 MLP4::EvalNetwork(float3 a_pos, float3 a_dir, uint4 a_idx) const
{
  float input[NN_INPUT_DIM];
  float output[NN_OUTPUT_DIM];
  input[0] = a_pos.x;
  input[1] = a_pos.y;
  input[2] = a_pos.z;
  input[3] = a_dir.x;
  input[4] = a_dir.y;
  input[5] = a_dir.z;

  LiteNN::MLPForward4LeakyReLU<NN_INPUT_DIM, NN_HIDDEN_DIM, NN_OUTPUT_DIM>(m_weights.data(), m_layers.data(), input, output);

  return float4(output[a_idx.x], output[a_idx.y], output[a_idx.z], output[a_idx.w]);
}

void MLP4::kernel1D_Eval(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    const float3 pos = float3(a_in[i*6+0], a_in[i*6+1], a_in[i*6+2]);
    const float3 dir = float3(a_in[i*6+3], a_in[i*6+4], a_in[i*6+5]);
    a_out[i] = EvalNetwork(pos, dir, a_idx[i]);
  }
}

void MLP4::Run(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_Eval(a_in, a_idx, a_out, a_size);
}
