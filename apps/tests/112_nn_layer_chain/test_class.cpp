#include "test_class.h"

void NNChain::kernel1D_EvalMLP4(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::MLPForward4LeakyReLU<NN_INPUT_DIM, NN_HIDDEN_DIM, NN_OUTPUT_DIM>(m_weights.data(), m_layers.data(), input, output);

    const uint4 idx = a_idx[i];
    a_out[i] = float4(output[idx.x], output[idx.y], output[idx.z], output[idx.w]);
  }
}

void NNChain::kernel1D_EvalChainFloat(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    float a[NN_HIDDEN_DIM], b[NN_HIDDEN_DIM];
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::LinearForward(m_weights.data(), m_layers[0], input, NN_INPUT_DIM, a, NN_HIDDEN_DIM);
    for(uint32_t j = 0; j < NN_HIDDEN_DIM; j++)
      a[j] = (a[j] > 0.0f) ? a[j] : a[j]*0.01f;
    LiteNN::LinearForward(m_weights.data(), m_layers[1], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    for(uint32_t j = 0; j < NN_HIDDEN_DIM; j++)
      b[j] = (b[j] > 0.0f) ? b[j] : b[j]*0.01f;
    LiteNN::LinearForward(m_weights.data(), m_layers[2], b, NN_HIDDEN_DIM, a, NN_HIDDEN_DIM);
    for(uint32_t j = 0; j < NN_HIDDEN_DIM; j++)
      a[j] = (a[j] > 0.0f) ? a[j] : a[j]*0.01f;
    LiteNN::LinearForward(m_weights.data(), m_layers[3], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    for(uint32_t j = 0; j < NN_HIDDEN_DIM; j++)
      b[j] = (b[j] > 0.0f) ? b[j] : b[j]*0.01f;
    LiteNN::LinearForward(m_weights.data(), m_layers[4], b, NN_HIDDEN_DIM, output, NN_OUTPUT_DIM);

    const uint4 idx = a_idx[i];
    a_out[i] = float4(output[idx.x], output[idx.y], output[idx.z], output[idx.w]);
  }
}

void NNChain::RunMLP4(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalMLP4(a_in, a_idx, a_out, a_size);
}

void NNChain::RunChainFloat(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalChainFloat(a_in, a_idx, a_out, a_size);
}
