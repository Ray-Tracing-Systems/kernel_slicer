#include <iostream>
#include <memory>
#include <chrono>
#include <cstdint>

#include "Numbers_generated_cuda.h"

#if KSLICER_CUDA_ASYNC // kslicer '-cuda_async 1': the work is put into a stream

// the same as Numbers_GPU of test_class_gpu.cpp (Vulkan): gives access to the plain members of the class on the device
//
class Numbers_GPU : public Numbers_Generated
{
public:
  void ReadPlainMembersCmd(kslicer_cuda::Stream a_stream)
  {
    kslicer_cuda::CopyFromDevice(m_uboHost, m_uboDev, sizeof(*m_uboHost), a_stream);
    kslicer_cuda::Sync(a_stream);
    ReadPlainMembers();
  }
};
#endif

int32_t array_summ_gpu(const int32_t* inArrayCPU, const size_t inArrayCPUSize, unsigned int a_preferredDeviceId)
{
  #if KSLICER_CUDA_ASYNC
  auto pGPUImpl = std::make_shared<Numbers_GPU>();                       // !!! USING GENERATED CODE !!!
  #else
  auto pGPUImpl = std::make_shared<Numbers_Generated>();                 // !!! USING GENERATED CODE !!!
  #endif
  pGPUImpl->CommitDeviceData();                                          // !!! USING GENERATED CODE !!!

  // the kernel reads one element more ('i <= a_dataSize'), as in the Vulkan version
  //
  const size_t bufferSize = (inArrayCPUSize+1)*sizeof(int32_t);          // !!! PARTICULAR THIS SAMPLE ISSUE !!!
  int32_t* arrayGPU = (int32_t*)kslicer_cuda::Malloc(bufferSize);
  #if KSLICER_CUDA_ASYNC
  kslicer_cuda::Stream stream = pGPUImpl->GetStream();
  kslicer_cuda::CopyToDevice(arrayGPU, inArrayCPU, bufferSize, stream);

  auto start = std::chrono::high_resolution_clock::now();
  pGPUImpl->CalcArraySummCmd(stream, arrayGPU, uint32_t(inArrayCPUSize)); // !!! USING GENERATED CODE !!!
  pGPUImpl->ReadPlainMembersCmd(stream);
  #else
  kslicer_cuda::CopyToDevice(arrayGPU, inArrayCPU, bufferSize);

  auto start = std::chrono::high_resolution_clock::now();
  pGPUImpl->CalcArraySummGPU(arrayGPU, uint32_t(inArrayCPUSize));       // !!! USING GENERATED CODE !!! (plain members are read back)
  #endif
  auto stop = std::chrono::high_resolution_clock::now();
  std::cout << std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count()/1000.f << " ms for execution" << std::endl;

  const int32_t resSumm = pGPUImpl->m_summ;
  kslicer_cuda::Free(arrayGPU);
  return resSumm;
}
