#pragma once
#include <vector>
#include <cstdint>

#include "neural.h"
#include "LiteMath.h"
using LiteMath::half;
using LiteMath::float4;
using LiteMath::uint4;

// The same network (as in test 104) evaluated in two ways:
//   'RunMLP4'       -- 'LiteNN::MLPForward4LeakyReLU', on GPU hidden activations stay in fp16 cooperative vectors;
//   'RunChainFloat' -- a chain of 5 'LiteNN::LinearForward' calls with float arrays between layers and LeakyReLU written by hand.
static constexpr uint32_t NN_INPUT_DIM  = 6;
static constexpr uint32_t NN_HIDDEN_DIM = 64;
static constexpr uint32_t NN_OUTPUT_DIM = 16;
static constexpr uint32_t NN_LAYERS     = 5;

class NNChain
{
public:
  NNChain(){}

  void SetNetwork(const float* a_matrices[NN_LAYERS], const float* a_biases[NN_LAYERS])
  {
    const uint32_t dims[NN_LAYERS+1] = {NN_INPUT_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_OUTPUT_DIM};
    m_weights.clear();
    m_layers.clear();
    for(uint32_t layer = 0; layer < NN_LAYERS; layer++)
      m_layers.push_back(LiteNN::AppendLayer(m_weights, a_matrices[layer], a_biases[layer], dims[layer], dims[layer+1]));
  }

  virtual void RunMLP4(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                       float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainFloat(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                             float4* a_out [[size("a_size")]], uint32_t a_size);

  virtual void CommitDeviceData() {}                                       // will be overriden in generated class
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {} // will be overriden in generated class

  void kernel1D_EvalMLP4(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainFloat(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);

  std::vector<half>          m_weights;
  std::vector<LiteNN::Layer> m_layers; // NN_LAYERS layers of one network
};
