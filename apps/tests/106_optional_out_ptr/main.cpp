#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<OptionalOut> CreateOptionalOut_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures OptionalOut_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<OptionalOut> CreateOptionalOut_Generated();
#endif
#ifdef USE_ISPC
std::shared_ptr<OptionalOut> CreateOptionalOut_ISPC();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  const uint32_t SIZE = 1000;
  std::vector<float> out(SIZE*9, 0.0f);

  std::shared_ptr<OptionalOut> pImpl = nullptr;
  ArgParser args(argc, argv);

  bool onGPU = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateOptionalOut_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto features = OptionalOut_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, a_preferredDeviceId);
    pImpl         = CreateOptionalOut_Generated(ctx, SIZE);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateOptionalOut_ISPC();
  else
  #endif
    pImpl = std::make_shared<OptionalOut>();

  std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");

  pImpl->CommitDeviceData();
  pImpl->Run(SIZE, out.data());

  std::cout << "out[9*10+0..8] = ";
  for(int k=0;k<9;k++)
    std::cout << out[9*10+k] << " ";
  std::cout << std::endl;

  JSONLog::write("out", out);
  JSONLog::saveToFile("zout_"+backendName+".json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
