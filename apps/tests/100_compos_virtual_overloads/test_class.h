#pragma once

#include <cstdint>
#include <memory>

struct IOperation
{
  virtual ~IOperation() = default;
  virtual uint32_t Evaluate(uint32_t a_value) const = 0;
  virtual uint32_t Evaluate(uint32_t a_value, uint32_t a_scale) const = 0;
  virtual uint32_t EvaluateFromBase(uint32_t a_value) const = 0;
  virtual IOperation* UnderlyingImpl(int a_id) { return this; }
};

struct BaseOperation : IOperation
{
  uint32_t Evaluate(uint32_t a_value, uint32_t a_scale) const override;
  uint32_t EvaluateFromBase(uint32_t a_value) const override;
};

struct Operation : BaseOperation
{
  uint32_t Evaluate(uint32_t a_value, uint32_t a_scale) const override;
  uint32_t Evaluate(uint32_t a_value) const override;

  uint32_t m_bias = 11;
};

class TestClass
{
public:
  TestClass();
  virtual ~TestClass() = default;

  virtual void Run(uint32_t tid, uint32_t* a_out [[size("tid")]]);
  virtual void RunBlock(uint32_t tid, uint32_t* a_out, uint32_t a_numPasses = 1);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}

protected:
  virtual void kernel_Evaluate(uint32_t tid, uint32_t* a_out);
  std::shared_ptr<IOperation> m_pOperation;
};
