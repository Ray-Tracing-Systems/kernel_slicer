#include <vector>
#include <iostream>
#include <memory>
#include <chrono>

#include "test_class_generated_cuda.h"

// the same as n_body_gpu of test_class_gpu.cpp (Vulkan): 'perform' gets a pointer to device memory
//
std::vector<nBody::BodyState> n_body_gpu(uint32_t seed, uint32_t iterations)
{
  std::vector<nBody::BodyState> outBodies(nBody::BODIES_COUNT);
  const size_t outSize = outBodies.size()*sizeof(outBodies[0]);

  auto pGPUImpl = std::make_shared<nBody_Generated>();          // !!! USING GENERATED CODE !!!
  pGPUImpl->setParameters(seed, iterations);
  pGPUImpl->CommitDeviceData();                                 // !!! USING GENERATED CODE !!!

  auto* outBodiesGPU = (nBody::BodyState*)kslicer_cuda::Malloc(outSize);

  auto start = std::chrono::high_resolution_clock::now();
  #if KSLICER_CUDA_ASYNC                                        // kslicer '-cuda_async 1': the work is put into a stream
  kslicer_cuda::Stream stream = pGPUImpl->GetStream();
  pGPUImpl->performCmd(stream, outBodiesGPU);                  // !!! USING GENERATED CODE !!!
  kslicer_cuda::CopyFromDevice(outBodies.data(), outBodiesGPU, outSize, stream);
  kslicer_cuda::Sync(stream);
  #else                                                         // simple synchronous code (default)
  pGPUImpl->performGPU(outBodiesGPU);                           // !!! USING GENERATED CODE !!!
  kslicer_cuda::CopyFromDevice(outBodies.data(), outBodiesGPU, outSize);
  #endif
  auto stop = std::chrono::high_resolution_clock::now();
  std::cout << std::chrono::duration_cast<std::chrono::microseconds>(stop - start).count()/1000.f << " ms for execution" << std::endl;

  kslicer_cuda::Free(outBodiesGPU);
  return outBodies;
}
