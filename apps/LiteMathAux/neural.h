#pragma once
////////////////////////////////////////////////////////////////////////////////////////////////////////////
// LiteNN: small fully connected networks evaluated per thread inside kernels.
//
// On GPU (Slang back end of kernel_slicer) 'LinearForward' becomes 'coopVecMatMulAdd' (cooperative vectors).
// The CPU implementation reproduces the GPU precision: weights, biases, the input and the result of every layer
// are fp16, accumulation is fp32. Intermediate arrays in user code are float.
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
//   3. Whole network: 'MLPForward4LeakyReLU<IN, HIDDEN, OUT>(m_weights.data(), m_layers.data() + first, in, out)'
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

namespace LiteNN
{
  using LiteMath::half;

  static constexpr uint32_t MATRIX_ALIGN = 32; // in elements of half
  static constexpr uint32_t BIAS_ALIGN   = 8;  // in elements of half
  static constexpr uint32_t ROW_ALIGN    = 8;  // in elements of half

  static inline uint32_t RowStride(uint32_t a_inDim) { return (a_inDim + ROW_ALIGN - 1) / ROW_ALIGN * ROW_ALIGN; }

  static inline float RoundToHalf(float x) { return float(half(x)); }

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
  static inline void LinearForward(const half* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                   const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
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
  }

  static inline void ReLU(float* a_data, uint32_t a_size)
  {
    for(uint32_t i = 0; i < a_size; i++)
      a_data[i] = (a_data[i] > 0.0f) ? a_data[i] : 0.0f;
  }

  /**
  \brief a_out = max(W*a_in + b, 0)
  */
  static inline void LinearForward_ReLU(const half* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                        const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    LinearForward(a_weights, a_matOffs, a_biasOffs, a_in, a_inDim, a_out, a_outDim);
    ReLU(a_out, a_outDim);
  }

  static inline void LinearForward(const half* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  static inline void LinearForward_ReLU(const half* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward_ReLU(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  ////////////////////////////////////////////////////////////////////////////////////////////////////////////
  ///////////////////////////// experimental: layers without cooperative vectors /////////////////////////////
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////
  //
  // The same 'LinearForward' calls are evaluated on GPU by ordinary loops (no cooperative vectors) when
  //   1. kernel_slicer is run with '-nn_impl loops': weights in a member vector ('half' or 'float') stay row-major in a buffer;
  //   2. weights are a 'float' member vector: there are no cooperative vectors for them, loops are always used;
  //   3. weights are a 'static constexpr float' array (inlined weights): it is copied to the shader as 'static const',
  //      offsets must be compile time constants: numbers or an element of a 'static constexpr LiteNN::Layer' table
  //      with a constant index; loops are unrolled, so the shader compiler sees every weight as a constant.
  // Layout is the same as for 'half' (see 'AppendLayer'). Functions below compute in fp32 without rounding to fp16.

  static inline void LinearForward(const float* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                   const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    const uint32_t stride = RowStride(a_inDim);
    for(uint32_t j = 0; j < a_outDim; j++)
    {
      const float* row = a_weights + a_matOffs + j*stride;
      float acc = 0.0f;
      for(uint32_t p = 0; p < a_inDim; p++)
        acc += row[p]*a_in[p];
      a_out[j] = acc + a_weights[a_biasOffs + j];
    }
  }

  static inline void LinearForward_ReLU(const float* a_weights, uint32_t a_matOffs, uint32_t a_biasOffs,
                                        const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    LinearForward(a_weights, a_matOffs, a_biasOffs, a_in, a_inDim, a_out, a_outDim);
    ReLU(a_out, a_outDim);
  }

  static inline void LinearForward(const float* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  static inline void LinearForward_ReLU(const float* a_weights, const Layer& a_layer, const float* a_in, uint32_t a_inDim, float* a_out, uint32_t a_outDim)
  {
    assert(a_layer.inDim == a_inDim && a_layer.outDim == a_outDim);
    LinearForward_ReLU(a_weights, a_layer.matOffs, a_layer.biasOffs, a_in, a_inDim, a_out, a_outDim);
  }

  // Four equal-width hidden layers with a 0.01 LeakyReLU, followed by a linear layer.
  // The Slang implementation keeps the hidden activations in FP16 cooperative vectors.
  template<uint32_t InDim, uint32_t HiddenDim, uint32_t OutDim>
  static inline void MLPForward4LeakyReLU(const half* a_weights, const Layer* a_layers,
                                         const float* a_in, float* a_out)
  {
    float hidden[2][HiddenDim];
    const auto activate = [](float* values)
    {
      const auto quantize = [](float value) { return LiteMath::f16tof32(LiteMath::f32tof16(value)); };
      const float slope = quantize(0.01f);
      for(uint32_t i = 0; i < HiddenDim; i++)
        values[i] = values[i] > 0.0f ? values[i] : quantize(values[i] * slope);
    };

    LinearForward(a_weights, a_layers[0], a_in, InDim, hidden[0], HiddenDim);
    activate(hidden[0]);
    for(uint32_t i = 1; i < 4; i++)
    {
      LinearForward(a_weights, a_layers[i], hidden[(i - 1) % 2], HiddenDim, hidden[i % 2], HiddenDim);
      activate(hidden[i % 2]);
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
  \param T        -- half or float (float weights are experimental, see above)
  */
  template<typename T>
  static inline Layer AppendLayer(std::vector<T>& a_weights, const float* a_matrix, const float* a_bias,
                                  uint32_t a_inDim, uint32_t a_outDim)
  {
    const uint32_t stride = RowStride(a_inDim);
    Layer res;
    res.inDim    = a_inDim;
    res.outDim   = a_outDim;
    res.matOffs  = uint32_t(a_weights.size() + MATRIX_ALIGN - 1) / MATRIX_ALIGN * MATRIX_ALIGN;
    res.biasOffs = (res.matOffs + a_outDim*stride + BIAS_ALIGN - 1) / BIAS_ALIGN * BIAS_ALIGN;
    a_weights.resize(res.biasOffs + a_outDim, T(0.0f));
    for(uint32_t j = 0; j < a_outDim; j++)
    {
      for(uint32_t p = 0; p < a_inDim; p++)
        a_weights[res.matOffs + j*stride + p] = T(a_matrix[j*a_inDim + p]);
      a_weights[res.biasOffs + j] = T(a_bias[j]);
    }
    return res;
  }
};
