#include <iostream>
#include <vector>
#include <memory>
#include <string>
#include <cstdint>
#include <cstdio>

#include "nn_brdf.h"  // first: 'neural.h' enables 'half' in LiteMath.h
#include "ArgParser.h"
#include "Image2d.h"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<NeuralBRDF> CreateNeuralBRDF_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures NeuralBRDF_Generated_ListRequiredDeviceFeatures();
#endif

// ./build/testapp [--gpu] [--width 512] [--height 288] [--lights 4] [--iters 1] [--variant all|inline|f32|f16]
// prints 'time(<variant>) = <avg> ms, min = <min> ms' (GPU time of the kernel with '-timestamps 1') and writes zout_<cpu|gpu>_<variant>.bmp
//
int main(int argc, const char** argv)
{
  ArgParser args(argc, argv);
  const bool        onGPU   = args.hasOption("--gpu");
  const uint32_t    width   = args.getOptionValue<int>("--width",  512);
  const uint32_t    height  = args.getOptionValue<int>("--height", 288);
  const uint32_t    lights  = args.getOptionValue<int>("--lights", 4);
  const int         iters   = args.getOptionValue<int>("--iters",  1);
  const std::string variant = args.getOptionValue<std::string>("--variant", "all");

  std::shared_ptr<NeuralBRDF> pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = NeuralBRDF_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, args.hasOption("--validation"), args.getOptionValue<int>("--gpu_id", 0));
    pImpl         = CreateNeuralBRDF_Generated(ctx, width*height);
  }
  else
  #endif
    pImpl = std::make_shared<NeuralBRDF>();

  pImpl->SetLights(lights);
  pImpl->CommitDeviceData();
  std::cout << "BRDF: hidden = " << BRDF_HIDDEN << ", " << width << "x" << height << ", lights = " << lights << std::endl;

  std::vector<uint32_t> image(width*height);
  const char* names[BRDF_VARIANTS]   = {"inline", "f32", "f16"};
  const char* kernels[BRDF_VARIANTS] = {"kernel2D_RenderInline", "kernel2D_RenderBufferF32", "kernel2D_RenderBufferF16"};
  for(uint32_t v = 0; v < BRDF_VARIANTS; v++)
  {
    if(variant != "all" && variant != names[v])
      continue;
    for(int iter = 0; iter < iters; iter++)
    {
      if(v == 0)      pImpl->RenderInline   (image.data(), width, height);
      else if(v == 1) pImpl->RenderBufferF32(image.data(), width, height);
      else            pImpl->RenderBufferF16(image.data(), width, height);
    }
    float timings[4] = {0,0,0,0};
    pImpl->GetExecutionTime(kernels[v], timings);
    std::cout << "time(" << names[v] << ") = " << timings[0] << " ms, min = " << timings[1] << " ms" << std::endl;
    const std::string fileName = std::string("zout_") + (onGPU ? "gpu_" : "cpu_") + names[v] + ".bmp";
    LiteImage::SaveBMP(fileName.c_str(), image.data(), width, height);
  }

  pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif
  return 0;
}
