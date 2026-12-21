#include <vector>
#include <memory>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>


#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
//#include "test_class_generated.h"
std::shared_ptr<SimpleTest> CreateSimpleTest_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures SimpleTest_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<SimpleTest> CreateSimpleTest_Generated();
#endif
#ifdef USE_ISPC
std::shared_ptr<SimpleTest> CreateSimpleTest_ISPC();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  std::vector<float> outputArray(8);
  for(size_t i=0;i<outputArray.size();i++)
    outputArray[i] = 0;

  std::shared_ptr<SimpleTest> pImpl = nullptr;
  ArgParser args(argc, argv);

  bool onGPU = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateSimpleTest_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto rdf = SimpleTest_Generated_ListRequiredDeviceFeatures();
    auto ctx = vk_utils::globalContextInit(rdf.extensionNames, enableValidationLayers, a_preferredDeviceId, &rdf.features2);
    pImpl    = CreateSimpleTest_Generated(ctx, 512*512);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateSimpleTest_ISPC();
  else
  #endif
    pImpl = std::make_shared<SimpleTest>();

  std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");

  pImpl->CommitDeviceData();
  pImpl->CalcAndAccum(512*512, outputArray.data(), unsigned(outputArray.size()));
  
  float outputArray2[8] = {};
  for(int i=0;i<outputArray.size();i++) {
    std::cout << i << "\t" << outputArray[i] << std::endl;
    outputArray2[i] = outputArray[i];
  }

  JSONLog::write("array", outputArray2);
  JSONLog::saveToFile("zout_"+backendName+".json");
  
  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
