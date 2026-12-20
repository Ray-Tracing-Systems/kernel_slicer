#pragma once
#include <vector>
#include <cstdint>

#include "neural.h"
#include "LiteMath.h"
using LiteMath::half;
using LiteMath::float4;
using LiteMath::uint4;

// The same network (as in test 104) evaluated in several ways:
//   'RunMLP4'          -- 'LiteNN::MLPForward4LeakyReLU', on GPU hidden activations stay in fp16 cooperative vectors;
//   'RunChainFloat'    -- a chain of 5 'LiteNN::LinearForward' calls, LeakyReLU written by hand: hidden arrays stay arrays;
//   'RunChainLib'      -- the same chain with 'LiteNN::LeakyReLU': on GPU hidden arrays become cooperative vectors, the result is bitwise equal to MLP4;
//   'RunChainOffs'     -- 'RunChainLib' with layers given by offsets (row-major weights 'm_weightsRM');
//   'RunChainMixed'    -- two arrays for all layers: the last layer writes 16 values to an array of 64, the result is read by elements;
//   'RunChainHelper'   -- hidden layers in a member function, the result is read in a free function: parameters become cooperative vectors;
//   'RunChainFallback' -- 'RunChainLib' where an element of one hidden array is written: it stays an array, the others become cooperative vectors.
//   'RunChainReLU'     -- 'LiteNN::LinearForward_ReLU' and 'LiteNN::ReLU' (another activation, so another result), and the extra layer
//                         16 -> 16 'm_layers[NN_LAYERS]' which reads and writes the first 16 elements of an array of 64.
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
    m_weightsRM.clear();
    for(uint32_t layer = 0; layer < NN_LAYERS; layer++)
    {
      m_layers.push_back(LiteNN::AppendLayer(m_weights, a_matrices[layer], a_biases[layer], dims[layer], dims[layer+1]));
      const LiteNN::Layer offs = LiteNN::AppendLayer(m_weightsRM, a_matrices[layer], a_biases[layer], dims[layer], dims[layer+1]);
      m_matOffsRM[layer]  = offs.matOffs;
      m_biasOffsRM[layer] = offs.biasOffs;
    }
    // extra layer 'x/2 + 1/8' for 'RunChainReLU', MLP4 does not use it
    std::vector<float> matrix(NN_OUTPUT_DIM*NN_OUTPUT_DIM, 0.0f), bias(NN_OUTPUT_DIM, 0.125f);
    for(uint32_t i = 0; i < NN_OUTPUT_DIM; i++)
      matrix[i*NN_OUTPUT_DIM + i] = 0.5f;
    m_layers.push_back(LiteNN::AppendLayer(m_weights, matrix.data(), bias.data(), NN_OUTPUT_DIM, NN_OUTPUT_DIM));
  }

  virtual void RunMLP4(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                       float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainFloat(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                             float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainLib(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                           float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainOffs(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                            float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainMixed(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                             float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainHelper(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                              float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainFallback(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                                float4* a_out [[size("a_size")]], uint32_t a_size);
  virtual void RunChainReLU(const float* a_in [[size("a_size*6")]], const uint4* a_idx [[size("a_size")]],
                            float4* a_out [[size("a_size")]], uint32_t a_size);

  virtual void CommitDeviceData() {}                                       // will be overriden in generated class
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {} // will be overriden in generated class

  void kernel1D_EvalMLP4(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainFloat(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainLib(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainOffs(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainMixed(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainHelper(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainFallback(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);
  void kernel1D_EvalChainReLU(const float* a_in, const uint4* a_idx, float4* a_out, uint32_t a_size);

  std::vector<half>          m_weights;
  void HiddenLayer(uint32_t a_layer, const float a_in[NN_HIDDEN_DIM], float a_out[NN_HIDDEN_DIM]) const;

  std::vector<LiteNN::Layer> m_layers; // NN_LAYERS layers of one network and the extra layer 16 -> 16

  std::vector<half> m_weightsRM;       // the same network, layers given by offsets: row-major on GPU
  uint32_t m_matOffsRM[NN_LAYERS];
  uint32_t m_biasOffsRM[NN_LAYERS];
};
