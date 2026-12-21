#include <iostream>
#include <vector>

#include "test_class.h"
#include "ArgParser.h"
#ifdef USE_VULKAN
#include "vk_context.h"
#endif
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
std::shared_ptr<TestClass> CreateTestClass_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures TestClass_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<TestClass> CreateTestClass_Generated();
#endif

int main(int argc, const char** argv)
{
  const ArgParser args(argc, argv);
  const bool onGPU = args.hasOption("--gpu");
  const uint32_t count = 257;
  std::vector<uint32_t> out(count);

  std::shared_ptr<TestClass> pImpl;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateTestClass_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = TestClass_Generated_ListRequiredDeviceFeatures();
    const auto ctx = vk_utils::globalContextInit(features, args.hasOption("--validation"), args.getOptionValue<int>("--gpu_id", 0));
    pImpl = CreateTestClass_Generated(ctx, count);
  }
  else
  #endif
    pImpl = std::make_shared<TestClass>();

  pImpl->CommitDeviceData();
  pImpl->RunBlock(count, out.data());
  pImpl.reset();
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif

  for(uint32_t i = 0; i < count; i++)
  {
    const uint32_t expected = 15u * i + 33u;
    if(out[i] != expected)
    {
      std::cerr << "out[" << i << "] = " << out[i] << ", expected " << expected << std::endl;
      return 1;
    }
  }

  JSONLog::write("out", out);
  JSONLog::saveToFile(onGPU ? "zout_gpu.json" : "zout_cpu.json");
  return 0;
}
