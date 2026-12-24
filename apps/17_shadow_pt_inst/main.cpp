#include <iostream>
#include <fstream>

#include "test_class.h"
#include "Image2d.h"
#include "ArgParser.h"

#if defined(USE_VULKAN)
#include "vk_context.h"
#include "test_class_generated.h"
std::shared_ptr<TestClass> CreateTestClass_Generated(int a_maxThreads, vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
#elif defined(USE_CUDA)
std::shared_ptr<TestClass> CreateTestClass_Generated(int a_maxThreads);
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  std::vector<uint32_t> pixelData(WIN_WIDTH*WIN_HEIGHT);
  std::vector<uint32_t> packedXY(WIN_WIDTH*WIN_HEIGHT);
  std::vector<float4>   realColor(WIN_WIDTH*WIN_HEIGHT);
  
  std::shared_ptr<TestClass> pImpl = nullptr;
  ArgParser args(argc, argv);

  bool onGPU = args.hasOption("--gpu");
  if(onGPU)
  {
    #if defined(USE_VULKAN)
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    std::vector<const char*> requiredExtensions;
    auto deviceFeatures = TestClass_Generated::ListRequiredDeviceFeatures(requiredExtensions);
    auto ctx            = vk_utils::globalContextInit(requiredExtensions, enableValidationLayers, a_preferredDeviceId, &deviceFeatures);
    pImpl               = CreateTestClass_Generated( WIN_WIDTH*WIN_HEIGHT, ctx, WIN_WIDTH*WIN_HEIGHT);
    #elif defined(USE_CUDA)
    pImpl               = CreateTestClass_Generated( WIN_WIDTH*WIN_HEIGHT);
    #endif
  }
  else
    pImpl = std::make_shared<TestClass>(WIN_WIDTH*WIN_HEIGHT);
  
  pImpl->LoadScene("../resources/HydraCore/hydra_app/tests/test_42/statex_00001.xml");
  pImpl->CommitDeviceData();

  // remember pitch-linear (x,y) for each thread to make our threading 1D
  //
  std::cout << "CastSingleRayBlock() ... " << std::endl; 
  pImpl->PackXYBlock(WIN_WIDTH, WIN_HEIGHT, packedXY.data(), 1);
  pImpl->CastSingleRayBlock(WIN_HEIGHT*WIN_HEIGHT, packedXY.data(), pixelData.data(), 1);
  
  if(onGPU)
    LiteImage::SaveBMP("zout_gpu.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  else
    LiteImage::SaveBMP("zout_cpu.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  
  const int PASS_NUMBER = 100;
  const float normConst = 1.0f/float(PASS_NUMBER);
  const float invGamma  = 1.0f / 2.2f;

  // now test path tracing
  //
  std::cout << "NaivePathTraceBlock() ... " << std::endl;
  memset(realColor.data(), 0, sizeof(float)*4*realColor.size());
  pImpl->SetIntegratorType(TestClass::INTEGRATOR_STUPID_PT);
  pImpl->UpdateMembersPlainData();
  pImpl->NaivePathTraceBlock(WIN_HEIGHT*WIN_HEIGHT, 6, packedXY.data(), realColor.data(), PASS_NUMBER);
  
  for(int i=0;i<WIN_HEIGHT*WIN_HEIGHT;i++)
  {
    float4 color = realColor[i]*normConst;
    color.x      = std::pow(color.x, invGamma);
    color.y      = std::pow(color.y, invGamma);
    color.z      = std::pow(color.z, invGamma);
    color.w      = 1.0f;
    pixelData[i] = RealColorToUint32(clamp(color, 0.0f, 1.0f));
  }
  
  if(onGPU)
    LiteImage::SaveBMP("zout_gpu2.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  else
    LiteImage::SaveBMP("zout_cpu2.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  
  std::cout << "ShadowPathTraceBlock() ... " << std::endl;
  memset(realColor.data(), 0, sizeof(float)*4*realColor.size());
  pImpl->SetIntegratorType(TestClass::INTEGRATOR_SHADOW_PT);
  pImpl->UpdateMembersPlainData();
  pImpl->ShadowPathTraceBlock(WIN_HEIGHT*WIN_HEIGHT, 6, packedXY.data(), realColor.data(), PASS_NUMBER);

  for(int i=0;i<WIN_HEIGHT*WIN_HEIGHT;i++)
  {
    float4 color = realColor[i]*normConst;
    color.x      = std::pow(color.x, invGamma);
    color.y      = std::pow(color.y, invGamma);
    color.z      = std::pow(color.z, invGamma);
    color.w      = 1.0f;
    pixelData[i] = RealColorToUint32(clamp(color, 0.0f, 1.0f));
  }

  if(onGPU)
    LiteImage::SaveBMP("zout_gpu3.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  else
    LiteImage::SaveBMP("zout_cpu3.bmp", pixelData.data(), WIN_WIDTH, WIN_HEIGHT);

  std::cout << std::endl;
  float timings[4] = {0,0,0,0};
  pImpl->GetExecutionTime("NaivePathTraceBlock", timings);
  std::cout << "NaivePathTraceBlock(exec)  = " << timings[0]              << " ms " << std::endl;
  std::cout << "NaivePathTraceBlock(copy)  = " << timings[1] + timings[2] << " ms " << std::endl;
  std::cout << "NaivePathTraceBlock(ovrh)  = " << timings[3]              << " ms " << std::endl;
  std::cout << std::endl;
  pImpl->GetExecutionTime("ShadowPathTraceBlock", timings);
  std::cout << "ShadowPathTraceBlock(exec) = " << timings[0]              << " ms " << std::endl;
  std::cout << "ShadowPathTraceBlock(copy) = " << timings[1] + timings[2] << " ms " << std::endl;
  std::cout << "ShadowPathTraceBlock(ovrh) = " << timings[3]              << " ms " << std::endl;

  pImpl = nullptr;
  #if defined(USE_VULKAN)
  vk_utils::globalContextDestroy();
  #endif  
  return 0;
}

