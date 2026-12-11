#pragma once
#include "LiteMath.h"
#include <cstdint>
#include <vector>

// Reduction to elements of member arrays: 'm_arr[k] += x' inside kernel loop.
//
class ArrayReduction
{
public:
  static constexpr int N   = 4;
  static constexpr int OUT = 11;

  ArrayReduction();

  virtual void Run(const float* a_in [[size("a_size")]], int a_size, float* a_out [[size("ArrayReduction::OUT")]]);

  virtual void kernel1D_Accum(const float* a_in, int size);
  virtual void kernel1D_CopyOut(float* a_out, int size);

  virtual void CommitDeviceData() {}                                       // will be overriden in generated class
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {} // will be overriden in generated class
protected:
  float    m_sumF[N];  // float: reduction via temp buffers and additional passes, variable index
  uint32_t m_cntU[N];  // uint: atomic add to global memory, variable index
  float    m_sumC[3];  // constant indices, element 1 is not changed
};
