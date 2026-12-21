#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <cstdint>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<TestClass> CreateTestClass_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
#endif
#if defined(USE_CUDA)
std::shared_ptr<TestClass> CreateTestClass_Generated();
#endif
#ifdef USE_ISPC
std::shared_ptr<TestClass> CreateTestClass_ISPC();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  std::vector<float> array(256);

  std::shared_ptr<TestClass> pImpl = nullptr;
  ArgParser args(argc, argv);

  bool onGPU  = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");
  
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateTestClass_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto ctx = vk_utils::globalContextGet(enableValidationLayers, a_preferredDeviceId);
    pImpl = CreateTestClass_Generated(ctx, array.size());
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateTestClass_ISPC();
  else
  #endif
    pImpl = std::make_shared<TestClass>();

  std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");

  pImpl->CommitDeviceData();
  pImpl->Test(unsigned(array.size()), array.data());

  for(int i=0;i<256;i++)
    std::cout << i << ", " << array[i] << std::endl;
  
  JSONLog::write("array", array);
  JSONLog::saveToFile("zout_"+backendName+".json");

  pImpl = nullptr;           // Vulkan objects of the class first, then the context
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
