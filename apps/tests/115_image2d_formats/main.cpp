#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>
#include <cmath>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<ImageFormats> CreateImageFormats_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures ImageFormats_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<ImageFormats> CreateImageFormats_Generated();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  ArgParser args(argc, argv);
  const bool onGPU = args.hasOption("--gpu");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;

  const int WIDTH = 200, HEIGHT = 120; // not multiples of the size of work groups
  std::vector<float4> pixels(WIDTH*HEIGHT);
  for(int y = 0; y < HEIGHT; y++)
    for(int x = 0; x < WIDTH; x++)
      pixels[y*WIDTH + x] = float4(float(x)/float(WIDTH), float(y)/float(HEIGHT), 0.5f + 0.5f*std::sin(0.1f*float(x + y)), 1.0f);
  Image2D<float4> image(WIDTH, HEIGHT, pixels.data());
  Image2D<float4> tinted(WIDTH, HEIGHT);
  std::vector<float> out(WIDTH*HEIGHT, 0.0f);

  std::shared_ptr<ImageFormats> pImpl = nullptr;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateImageFormats_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = ImageFormats_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, args.getOptionValue<int>("--gpu_id", 0));
    pImpl         = CreateImageFormats_Generated(ctx, WIDTH*HEIGHT);
  }
  else
  #endif
    pImpl = std::make_shared<ImageFormats>();

  pImpl->Init(WIDTH, HEIGHT);
  pImpl->CommitDeviceData();
  pImpl->Run(WIDTH, HEIGHT, image, tinted, out.data());

  std::vector<float> texels; // the output image of the control function
  texels.reserve(WIDTH*HEIGHT*4);
  for(int i = 0; i < WIDTH*HEIGHT; i++)
  {
    const float4 c = tinted.data()[i];
    texels.insert(texels.end(), {c.x, c.y, c.z, c.w});
  }
  std::cout << "out[" << WIDTH*HEIGHT/2 + WIDTH/2 << "] = " << out[WIDTH*HEIGHT/2 + WIDTH/2] << std::endl;

  JSONLog::write("out", out);
  JSONLog::write("image", texels);
  JSONLog::saveToFile(onGPU ? "zout_gpu.json" : "zout_cpu.json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif
  return 0;
}
