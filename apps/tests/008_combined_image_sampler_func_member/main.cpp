#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <cassert>

#include "test_class.h"
#include "ArgParser.h"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<TestCombinedImage> CreateTestCombinedImage_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
#endif
#if defined(USE_CUDA)
std::shared_ptr<TestCombinedImage> CreateTestCombinedImage_Generated();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif
  
  uint32_t width  = 512;
  uint32_t height = 512;
  std::vector<uint32_t> color(width*height);
 
  ArgParser args(argc, argv);
  bool onGPU = args.hasOption("--gpu");

  std::shared_ptr<TestCombinedImage> pImpl = nullptr;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateTestCombinedImage_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto ctx = vk_utils::globalContextGet(enableValidationLayers, a_preferredDeviceId);
    pImpl = CreateTestCombinedImage_Generated(ctx, width*height);
  }
  else
  #endif
    pImpl = std::make_shared<TestCombinedImage>();

  pImpl->CommitDeviceData();

  pImpl->Run(width, height, color.data());

  if(onGPU)
    LiteImage::SaveBMP("zout_gpu.bmp", color.data(), width, height);  
  else
    LiteImage::SaveBMP("zout_cpu.bmp", color.data(), width, height);  

  pImpl = nullptr;           // Vulkan objects of the class first, then the context
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
