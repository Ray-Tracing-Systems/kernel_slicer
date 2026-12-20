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

void NNChain::kernel1D_EvalChainLib(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    float a[NN_HIDDEN_DIM], b[NN_HIDDEN_DIM];
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::LinearForward(m_weights.data(), m_layers[0], input, NN_INPUT_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[1], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(b, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[2], b, NN_HIDDEN_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[3], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(b, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[4], b, NN_HIDDEN_DIM, output, NN_OUTPUT_DIM);

    const uint4 idx = a_idx[i];
    a_out[i] = float4(output[idx.x], output[idx.y], output[idx.z], output[idx.w]);
  }
}

void NNChain::kernel1D_EvalChainOffs(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    float a[NN_HIDDEN_DIM];
    float b[NN_HIDDEN_DIM];
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::LinearForward(m_weightsRM.data(), m_matOffsRM[0], m_biasOffsRM[0], input, NN_INPUT_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weightsRM.data(), m_matOffsRM[1], m_biasOffsRM[1], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(b, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weightsRM.data(), m_matOffsRM[2], m_biasOffsRM[2], b, NN_HIDDEN_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weightsRM.data(), m_matOffsRM[3], m_biasOffsRM[3], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(b, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weightsRM.data(), m_matOffsRM[4], m_biasOffsRM[4], b, NN_HIDDEN_DIM, output, NN_OUTPUT_DIM);

    const uint4 idx = a_idx[i];
    a_out[i] = float4(output[idx.x], output[idx.y], output[idx.z], output[idx.w]);
  }
}

void NNChain::kernel1D_EvalChainFallback(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    float a[NN_HIDDEN_DIM], b[NN_HIDDEN_DIM], c[NN_HIDDEN_DIM]; // 'c' is read by elements below, so it stays an array
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::LinearForward(m_weights.data(), m_layers[0], input, NN_INPUT_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[1], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(b, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[2], b, NN_HIDDEN_DIM, c, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(c, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[3], c, NN_HIDDEN_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LeakyReLU(a, NN_HIDDEN_DIM, 0.01f);
    LiteNN::LinearForward(m_weights.data(), m_layers[4], a, NN_HIDDEN_DIM, output, NN_OUTPUT_DIM);

    const uint4 idx = a_idx[i];
    a_out[i] = float4(output[idx.x], output[idx.y], output[idx.z], output[idx.w]) + float4(c[idx.x]);
  }
}

void NNChain::kernel1D_EvalChainReLU(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  for(uint32_t i=0; i<a_size; i++)
  {
    float input[NN_INPUT_DIM];
    float output[NN_OUTPUT_DIM];
    float a[NN_HIDDEN_DIM], b[NN_HIDDEN_DIM];
    for(uint32_t j = 0; j < NN_INPUT_DIM; j++)
      input[j] = a_in[i*NN_INPUT_DIM + j];

    LiteNN::LinearForward_ReLU(m_weights.data(), m_layers[0], input, NN_INPUT_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LinearForward(m_weights.data(), m_layers[1], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
    LiteNN::ReLU(b, NN_HIDDEN_DIM);
    LiteNN::LinearForward_ReLU(m_weightsRM.data(), m_matOffsRM[2], m_biasOffsRM[2], b, NN_HIDDEN_DIM, a, NN_HIDDEN_DIM);
    LiteNN::LinearForward_ReLU(m_weights.data(), m_layers[3], a, NN_HIDDEN_DIM, b, NN_HIDDEN_DIM);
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

void NNChain::RunChainLib(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalChainLib(a_in, a_idx, a_out, a_size);
}

void NNChain::RunChainOffs(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalChainOffs(a_in, a_idx, a_out, a_size);
}

void NNChain::RunChainFallback(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalChainFallback(a_in, a_idx, a_out, a_size);
}

void NNChain::RunChainReLU(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size)
{
  kernel1D_EvalChainReLU(a_in, a_idx, a_out, a_size);
}
