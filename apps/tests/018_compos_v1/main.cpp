#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <string>

#include "test_class.h"
#include "Image2d.h"
#include "ArgParser.h"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<TestClass> CreateTestClass_Generated(int w, int h, vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated); 
vk_utils::VulkanDeviceFeatures TestClass_Generated_ListRequiredDeviceFeatures();
#endif
#ifdef USE_ISPC
std::shared_ptr<TestClass> CreateTestClass_ISPC(int w, int h);
#endif
#if defined(USE_CUDA)
std::shared_ptr<TestClass> CreateTestClass_Generated(int w, int h);
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  ArgParser args(argc, argv);
  bool onGPU  = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");

  std::shared_ptr<TestClass> pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto deviceFeatures = TestClass_Generated_ListRequiredDeviceFeatures();
    auto ctx            = vk_utils::globalContextInit(deviceFeatures, enableValidationLayers, a_preferredDeviceId);
    //auto ctx = vk_utils::globalContextGet(enableValidationLayers, a_preferredDeviceId);
    pImpl = CreateTestClass_Generated(WIN_WIDTH, WIN_HEIGHT, ctx, WIN_WIDTH*WIN_HEIGHT);
  }
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateTestClass_ISPC(WIN_WIDTH, WIN_HEIGHT);
  #endif
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateTestClass_Generated(WIN_WIDTH, WIN_HEIGHT);
  #endif
  if(pImpl == nullptr)
    pImpl = std::make_shared<TestClass>(WIN_WIDTH, WIN_HEIGHT);
  
  std::vector<uint> pixelData(WIN_WIDTH*WIN_HEIGHT);  

  pImpl->CommitDeviceData();  
  pImpl->BFRT_ReadAndComputeBlock(WIN_WIDTH, WIN_HEIGHT, pixelData.data(), 1);
    
  if(onGPU)
    LiteImage::SaveBMP("zout_gpu.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  else if(onISPC)
    LiteImage::SaveBMP("zout_ispc.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  else
    LiteImage::SaveBMP("zout_cpu.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  
  float timings[4] = {0,0,0,0};
  pImpl->GetExecutionTime("BFRT_ReadAndCompute", timings);
  std::cout << "BFRT_ReadAndCompute(exec) = " << timings[0] << " ms " << std::endl;

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();  
  #endif
  return 0;
}