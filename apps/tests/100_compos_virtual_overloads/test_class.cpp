#include "test_class.h"

uint32_t BaseOperation::Evaluate(uint32_t a_value, uint32_t a_scale) const
{
  return a_value * a_scale;
}

uint32_t BaseOperation::EvaluateFromBase(uint32_t a_value) const
{
  return Evaluate(a_value, 5u);
}

uint32_t Operation::Evaluate(uint32_t a_value, uint32_t a_scale) const
{
  return a_value * a_scale + m_bias;
}

uint32_t Operation::Evaluate(uint32_t a_value) const
{
  // This call used to resolve to the one-argument overload during extraction.
  return Evaluate(a_value, 3u);
}

TestClass::TestClass() : m_pOperation(std::make_shared<Operation>())
{
}

void TestClass::kernel_Evaluate(uint32_t tid, uint32_t* a_out)
{
  a_out[tid] = m_pOperation->Evaluate(tid, 7u) + m_pOperation->Evaluate(tid)
             + m_pOperation->EvaluateFromBase(tid);
}

void TestClass::Run(uint32_t tid, uint32_t* a_out)
{
  kernel_Evaluate(tid, a_out);
}

void TestClass::RunBlock(uint32_t tid, uint32_t* a_out, uint32_t a_numPasses)
{
  for(uint32_t i = 0; i < tid; i++)
    for(uint32_t pass = 0; pass < a_numPasses; pass++)
      Run(i, a_out);
}
