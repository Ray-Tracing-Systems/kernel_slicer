#include <vector>
#include <memory>
#include <cstdint>
#include <iostream>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<ArrayReduction> CreateArrayReduction_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures ArrayReduction_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<ArrayReduction> CreateArrayReduction_Generated();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  ArgParser args(argc, argv);
  const int size = args.getOptionValue<int>("--size", 1000*1000 + 3); // > 256*256: several additional reduction passes; not multiple of work group size
  std::vector<float> input(size), output(ArrayReduction::OUT);
  for(int i=0;i<size;i++)
    input[i] = float(i % 3); // integer sums are exact in float

  std::shared_ptr<ArrayReduction> pImpl = nullptr;

  bool onGPU = args.hasOption("--gpu");
  if(onGPU)
  {
    #if defined(USE_CUDA)
    pImpl = CreateArrayReduction_Generated();
    #elif defined(USE_VULKAN)
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto devFeatures = ArrayReduction_Generated_ListRequiredDeviceFeatures();
    auto ctx         = vk_utils::globalContextInit(devFeatures, enableValidationLayers, a_preferredDeviceId);
    pImpl            = CreateArrayReduction_Generated(ctx, size);
    #endif
  }
  else
    pImpl = std::make_shared<ArrayReduction>();

  std::string backendName = onGPU ? "gpu" : "cpu";

  pImpl->CommitDeviceData();
  pImpl->Run(input.data(), size, output.data());

  for(size_t k=0;k<output.size();k++)
    std::cout << "out[" << k << "] = " << output[k] << std::endl;

  JSONLog::write("out", output);
  JSONLog::saveToFile("zout_"+backendName+".json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
