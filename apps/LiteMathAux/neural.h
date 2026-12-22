#pragma once
////////////////////////////////////////////////////////////////////////////////////////////////////////////
// LiteNN: small fully connected networks evaluated per thread inside kernels.
//
// On GPU (Slang back end of kernel_slicer) 'LinearForward' becomes 'coopVecMatMulAdd' (cooperative vectors).
// The CPU implementation reproduces the GPU precision: weights, biases, the input and the result of every layer
// are fp16, accumulation is fp32. Intermediate arrays in user code are float.
//
// Fast chains of layers: on GPU a local float array 'a[N]' becomes an fp16 cooperative vector, so activations stay in
// registers between layers (kslicer option '-litenn_coopvec', on by default; the log lists such arrays and why others are not),
// if every use of it is one of:
//   1. input or output of 'LinearForward', 'LinearForward_ReLU', data of 'ReLU', 'LeakyReLU' with size <= N
//      (one array may serve layers of different sizes, the first elements are used);
//   2. reading an element 'a[i]';
//   3. an argument of a function (or a member function) with parameter 'float p[N]' / 'const float p[N]' which follows
//      the same rules and gets only such arrays of size N in all calls.
// Its values are always representable in fp16, so the result does not change. Any other use (writing 'a[i] = x', a pointer,
// another LiteNN function) leaves it an array: correct, but about 2x slower.
//
//   float a[HIDDEN], b[HIDDEN];                                            // both become 'CoopVec<half, HIDDEN>'
//   LiteNN::LinearForward(m_weights.data(), m_layers[0], input, IN, a, HIDDEN);
//   LiteNN::LeakyReLU(a, HIDDEN, 0.01f);                                   // not a loop over 'a[i]'
//   LiteNN::LinearForward(m_weights.data(), m_layers[1], a, HIDDEN, b, HIDDEN);
//   LiteNN::LeakyReLU(b, HIDDEN, 0.01f);
//   LiteNN::LinearForward(m_weights.data(), m_layers[2], b, HIDDEN, output, OUT);
//
// Write the chain explicitly: swapping pointers to arrays between layers is not supported in shaders.
//
// Weights of all layers (and of all networks) are stored in one 'std::vector<half>' member of the main class.
// One layer with 'inDim' inputs and 'outDim' outputs is a row-major matrix 'outDim x RowStride(inDim)'
// at 'matOffs' followed (not necessarily immediately) by 'outDim' biases at 'biasOffs'. Offsets are in elements
// of 'half'. Use 'AppendLayer' on the host to pack layers with the alignment the GPU needs:
//   matOffs  is a multiple of MATRIX_ALIGN (64 bytes),
//   biasOffs is a multiple of BIAS_ALIGN   (16 bytes),
//   rows are padded to ROW_ALIGN elements  (16 bytes).
//
// Two ways to address a layer in kernels:
//   1. Offsets: 'LinearForward(m_weights.data(), matOffs, biasOffs, in, inDim, out, outDim)'.
//      The GPU reads the same row-major layout as the CPU, so offsets may be computed in any way.
//   2. Table of layers: 'LinearForward(m_weights.data(), m_layers[id], in, inDim, out, outDim)', where 'm_layers' is
//      a 'std::vector<LiteNN::Layer>' member filled by 'AppendLayer'. kernel_slicer finds the pair 'm_weights/m_layers'
//      by such calls; the generated 'CommitDeviceData()' repacks the matrices to the faster 'InferencingOptimal' layout
//      and uploads 'm_layers' with GPU offsets. So in kernels take offsets only from the table and never compute them;
//      one weights vector can not be used in both ways.
//   3. Whole network (kept for compatibility, a chain of calls is as fast): 'MLPForward4LeakyReLU<IN, HIDDEN, OUT>(m_weights.data(), m_layers.data() + first, in, out)'
//      evaluates 5 layers 'm_layers[first..first+4]' (IN->HIDDEN, 3 x HIDDEN->HIDDEN with LeakyReLU after each of
//      the 4 hidden layers, HIDDEN->OUT); on GPU hidden activations stay in fp16 cooperative vectors. The table is
//      used as in 2; '+ first' is optional, so one table may hold several networks (for example, one per object).
//      Write the offset exactly as 'm_layers.data() + first'. Threads of one subgroup that use different networks
//      are much slower (2.2x in test 105 on RTX 4090): group the work by network if possible.
//
// Rules for kernels:
//   1. 'a_inDim' and 'a_outDim' must be compile time constants (literal, constexpr, #define).
//   2. 'a_in' and 'a_out' are different arrays; their sizes are at least 'a_inDim' and 'a_outDim'.
//   3. weights and table of layers are passed directly as members: 'm_weights.data()', 'm_layers[expr]', 'm_layers.data() + expr'.
////////////////////////////////////////////////////////////////////////////////////////////////////////////

#include <vector>
#include <cstdint>
#include <cassert>

#ifndef HALFFLOAT
#define HALFFLOAT
#endif
#include "LiteMath.h"

// CUDA back end of kernel_slicer: functions for kernels are '__host__ __device__' (LM_HD of LiteMathCU.h), the generated
// kernels include this file; with the main LiteMath.h the mark is empty
#ifndef LM_HD
#define LM_HD
#endif

namespace LiteNN
{
  using LiteMath::half;

  static constexpr uint32_t MATRIX_ALIGN = 32; // in elements of half
  static constexpr uint32_t BIAS_ALIGN   = 8;  // in elements of half
  static constexpr uint32_t ROW_ALIGN    = 8;  // in elements of half

  static LM_HD inline uint32_t RowStride(uint32_t a_inDim) { return (a_inDim + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

  static LM_HD inline float RoundToHalf(float x) { return float(half(x)); }

  struct Layer
  {
    uint32_t matOffs;   ///< offset of matrix in elements of half
    uint32_t biasOffs;  ///< offset of biases in elements of half
    uint32_t inDim;
    uint32_t outDim;
  };

  /**
  \brief a_out = W*a_in + b, W and b are taken from a_weights at a_matOffs and a_biasOffs
  */
  static LM_HD inline void LinearForward(const half* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                         const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
  #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    // GPU thread: no local copy of the input (a large local array is slow), every row rounds the input to fp16 again; the same result
    const uint32_t stride = RowStride(a_inDim);
    for(uint32_t j = 0; j < a_outDim; j++)
    {
      const half* row = a_weights + a_matOffs + j*stride;
      float acc = 0.0f;
      for(uint32_t p = 0; p < a_inDim; p++)
        acc += float(row[p])*RoundToHalf(a_in[p]);
      a_out[j] = RoundToHalf(acc + float(a_weights[a_biasOffs + j]));
    }
  #else
    float in[1024];
    for(uint32_t p = 0; p < a_inDim; p++)
      in[p] = RoundToHalf(a_in[p]);
    const uint32_t stride = RowStride(a_inDim);
    for(uint32_t j = 0; j < a_outDim; j++)
    {
      const half* row = a_weights + a_matOffs + j*stride;
      float acc = 0.0f;
      for(uint32_t p = 0; p < a_inDim; p++)
        acc += float(row[p])*in[p];
      a_out[j] = RoundToHalf(acc + float(a_weights[a_biasOffs + j]));
    }
  #endif
  }

  static LM_HD inline void ReLU(float* a_data, uint32_t a_size)
  {
    for(uint32_t i = 0; i < a_size; i++)
      a_data[i] = (a_data[i] > 0.0f) ? a_data[i] : 0.0f;
  }

  /**
  \brief a_data[i] = max(a_data[i], a_data[i]*a_slope) in fp16: the slope and the result are rounded to fp16 as on GPU,
         so the values stay representable in fp16 and the array may be kept in a cooperative vector on GPU
  */
  static LM_HD inline void LeakyReLU(float* a_data, uint32_t a_size, float a_slope)
  {
    const float slope = RoundToHalf(a_slope);
    for(uint32_t i = 0; i < a_size; i++)
      a_data[i] = RoundToHalf((a_data[i] > 0.0f) ? a_data[i] : a_data[i]*slope);
  }

  /**
  \brief a_out = max(W*a_in + b, 0)
  */
  static LM_HD inline void LinearForward_ReLU(const half* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                        const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    LinearForward(a_weights, a_matOffs, a_biasOffs, a_in, a_inDim, a_out, a_outDim);
    ReLU(a_out, a_outDim);
  }

  static LM_HD inline void LinearForward(const half* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  static LM_HD inline void LinearForward_ReLU(const half* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward_ReLU(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  // Four equal-width hidden layers with a 0.01 LeakyReLU, followed by a linear layer.
  // The Slang implementation keeps the hidden activations in FP16 cooperative vectors.
  template<uint32_t InDim, uint32_t HiddenDim, uint32_t OutDim>
  static LM_HD inline void MLPForward4LeakyReLU(const half* a_weights, const Layer* a_layers,
                                         const float* a_in, float* a_out)
  {
    float hidden[2][HiddenDim];
    LinearForward(a_weights, a_layers[0], a_in, InDim, hidden[0], HiddenDim);
    LeakyReLU(hidden[0], HiddenDim, 0.01f);
    for(uint32_t i = 1; i < 4; i++)
    {
      LinearForward(a_weights, a_layers[i], hidden[(i - 1) % 2], HiddenDim, hidden[i % 2], HiddenDim);
      LeakyReLU(hidden[i % 2], HiddenDim, 0.01f);
    }
    LinearForward(a_weights, a_layers[4], hidden[1], HiddenDim, a_out, OutDim);
  }

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////
  ////////////////////////////// block level functions (block expansion kernels) /////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////
  //
  // Functions with suffix 'Block' process a batch of vectors stored in arrays of the block (shared memory).
  // They are called from the code of a block of a 'kernelBE1D_' kernel, not from '[[parallel]]' loops:
  // all threads of the work group execute them together. On GPU they use cooperative matrices
  // (Slang back end, VK_KHR_cooperative_matrix), fp16 inputs and fp32 accumulation.
  //
  // Rules:
  //   1. 'a_inDim', 'a_outDim' and 'a_batch' are compile time constants, multiples of BLOCK_TILE;
  //   2. weights are passed as 'm_weights.data()' with offsets (layers are packed by 'AppendLayer');
  //   3. 'a_in' and 'a_out' are different arrays of the block, row-major: row 'b' is vector 'b' of the batch.

  static constexpr uint32_t BLOCK_TILE = 16;

  /**
  \brief a_out[b] = W*a_in[b] + bias for every vector 'b' of the batch; 'a_in' is 'a_batch x a_inDim' (fp16),
         'a_out' is 'a_batch x a_outDim' (fp32); the result is not rounded to fp16
  */
  static inline void LinearForwardBlock(const half* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                        const half* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim, uint32_t a_batch)
  {
    assert(a_inDim % BLOCK_TILE == 0 && a_outDim % BLOCK_TILE == 0 && a_batch % BLOCK_TILE == 0);
    const uint32_t stride = RowStride(a_inDim);
    for(uint32_t b = 0; b < a_batch; b++)
    {
      for(uint32_t j = 0; j < a_outDim; j++)
      {
        const half* row = a_weights + a_matOffs + j*stride;
        float acc = 0.0f;
        for(uint32_t p = 0; p < a_inDim; p++)
          acc += float(row[p])*float(a_in[b*a_inDim + p]);
        a_out[b*a_outDim + j] = acc + float(a_weights[a_biasOffs + j]);
      }
    }
  }

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////
  //////////////////////////////////////////// host side helpers /////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////

  /**
  \brief append one layer to a_weights with GPU alignment
  \param a_matrix -- row-major float matrix a_outDim x a_inDim
  \param a_bias   -- a_outDim floats
  */
  static inline Layer AppendLayer(std::vector<half>& a_weights, const float* a_matrix, const float* a_bias,
                                         uint32_t a_inDim, uint32_t a_outDim)
  {
    const uint32_t stride = RowStride(a_inDim);
    Layer res;
    res.inDim    = a_inDim;
    res.outDim   = a_outDim;
    res.matOffs  = uint32_t(a_weights.size() + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
    res.biasOffs = (res.matOffs + a_outDim*stride + BIAS_ALIGN - 1) / BIAS_ALIGN * BIAS_ALIGN;
    a_weights.resize(res.biasOffs + a_outDim, half(0.0f));
    for(uint32_t j = 0; j < a_outDim; j++)
    {
      for(uint32_t p = 0; p < a_inDim; p++)
        a_weights[res.matOffs + j*stride + p] = half(a_matrix[j*a_inDim + p]);
      a_weights[res.biasOffs + j] = half(a_bias[j]);
    }
    return res;
  }
};
