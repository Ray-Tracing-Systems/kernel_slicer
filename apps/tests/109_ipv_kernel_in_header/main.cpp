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
std::shared_ptr<HeaderKernels> CreateHeaderKernels_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures HeaderKernels_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<HeaderKernels> CreateHeaderKernels_Generated();
#endif
#ifdef USE_ISPC
std::shared_ptr<HeaderKernels> CreateHeaderKernels_ISPC();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  const uint32_t SIZE = 1000;
  std::vector<float> out(SIZE, 0.0f);
  std::vector<float> box(8, 0.0f);

  std::shared_ptr<HeaderKernels> pImpl = nullptr;
  ArgParser args(argc, argv);

  bool onGPU = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateHeaderKernels_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto features = HeaderKernels_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, a_preferredDeviceId);
    pImpl         = CreateHeaderKernels_Generated(ctx, SIZE);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateHeaderKernels_ISPC();
  else
  #endif
    pImpl = std::make_shared<HeaderKernels>();

  std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");

  pImpl->PrintInfo();
  pImpl->CommitDeviceData();
  pImpl->Run(SIZE, out.data(), box.data());

  std::cout << "out[10] = ";
  for(int k=0;k<1;k++)
    std::cout << out[10+k] << " ";
  std::cout << std::endl;

  JSONLog::write("out", out);
  JSONLog::write("box", box);
  JSONLog::saveToFile("zout_"+backendName+".json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
