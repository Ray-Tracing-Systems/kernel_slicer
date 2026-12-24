#include <iostream>
#include <fstream>
#include <vector>
#include <memory>
#include <string>

#include "test_class.h"
#include "Image2d.h"
#include "ArgParser.h"

#if defined(USE_VULKAN)
#include "vk_copy.h"
// the problem in this sample is that LoadScene should be called after InitVulkanObjects ... need to think.
#include "vk_context.h"
std::shared_ptr<TestClass> CreateTestClass_Generated(int a_maxThreads, vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
#elif defined(USE_CUDA)
std::shared_ptr<TestClass> CreateTestClass_Generated(int a_maxThreads);
#endif
#ifdef USE_ISPC
std::shared_ptr<TestClass> CreateTestClass_ISPC(int a_maxThreads);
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

  bool onGPU  = args.hasOption("--gpu");
  bool onISPC = args.hasOption("--ispc");
  const std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");
  if(onGPU)
  {
    #if defined(USE_VULKAN)
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto ctx = vk_utils::globalContextGet(enableValidationLayers, a_preferredDeviceId);
    pImpl    = CreateTestClass_Generated(WIN_WIDTH*WIN_HEIGHT, ctx, WIN_WIDTH*WIN_HEIGHT);
    #elif defined(USE_CUDA)
    pImpl    = CreateTestClass_Generated(WIN_WIDTH*WIN_HEIGHT);
    #endif
  }
  #ifdef USE_ISPC
  else if(onISPC)
    pImpl = CreateTestClass_ISPC(WIN_WIDTH*WIN_HEIGHT);
  #endif
  else
    pImpl = std::make_shared<TestClass>(WIN_WIDTH*WIN_HEIGHT);

  pImpl->LoadScene("../10_virtual_func_rt_test1/cornell_collapsed.bvh", "../10_virtual_func_rt_test1/cornell_collapsed.vsgf", false);
  pImpl->CommitDeviceData(); // create internal GPU resources and copy data there

  // remember pitch-linear (x,y) for each thread to make our threading 1D
  //
  pImpl->PackXYBlock(WIN_WIDTH, WIN_HEIGHT, packedXY.data(), 1);
  
  // test simple ray casting
  //
  pImpl->CastSingleRayBlock(WIN_HEIGHT*WIN_HEIGHT, packedXY.data(), pixelData.data(), 1);
  
  LiteImage::SaveBMP(("zout_" + backendName + ".bmp").c_str(), pixelData.data(), WIN_WIDTH, WIN_HEIGHT);

  // now test path tracing //
  //
  const int PASS_NUMBER = 1000;
  pImpl->NaivePathTraceBlock(WIN_HEIGHT*WIN_HEIGHT, 6, packedXY.data(), realColor.data(), PASS_NUMBER);

  const float normConst = 1.0f/float(PASS_NUMBER);
  const float invGamma  = 1.0f / 2.2f;

  for(int i=0;i<WIN_HEIGHT*WIN_HEIGHT;i++)
  {
    float4 color = realColor[i]*normConst;
    color.x      = powf(color.x, invGamma);
    color.y      = powf(color.y, invGamma);
    color.z      = powf(color.z, invGamma);
    color.w      = 1.0f;
    pixelData[i] = RealColorToUint32(clamp(color, 0.0f, 1.0f));
  }

  LiteImage::SaveBMP(("zout_" + backendName + "2.bmp").c_str(), pixelData.data(), WIN_WIDTH, WIN_HEIGHT);
  
  float timings[4] = {0,0,0,0};
  pImpl->GetExecutionTime("NaivePathTraceBlock", timings);
  std::cout << "NaivePathTraceBlock(exec) = " << timings[0]              << " ms " << std::endl;
  std::cout << "NaivePathTraceBlock(copy) = " << timings[1] + timings[2] << " ms " << std::endl;
  std::cout << "NaivePathTraceBlock(ovrh) = " << timings[3]              << " ms " << std::endl;

  pImpl = nullptr;
  #if defined(USE_VULKAN)
  vk_utils::globalContextDestroy();
  #endif  
  return 0;
}