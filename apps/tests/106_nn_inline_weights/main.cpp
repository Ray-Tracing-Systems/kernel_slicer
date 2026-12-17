#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>
#include <random>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<NNVariants> CreateNNVariants_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures NNVariants_Generated_ListRequiredDeviceFeatures();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif
  ArgParser args(argc, argv);
  const uint32_t SIZE = args.getOptionValue<int>("--size", 100000);

  std::mt19937 gen(777);
  std::uniform_real_distribution<float> distIn(-1.0f, 1.0f);
  std::vector<float> input(SIZE*6);
  for(auto& x : input) x = distIn(gen);
  std::vector<float4> out(SIZE*NN_VARIANTS);

  std::shared_ptr<NNVariants> pImpl = nullptr;

  bool onGPU = args.hasOption("--gpu");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto features = NNVariants_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, a_preferredDeviceId);
    pImpl         = CreateNNVariants_Generated(ctx, SIZE);
  }
  else
  #endif
    pImpl = std::make_shared<NNVariants>();

  std::string backendName = onGPU ? "gpu" : "cpu";

  pImpl->CommitDeviceData();
  pImpl->Run(input.data(), out.data(), SIZE);

  float timings[4] = {0,0,0,0};
  pImpl->GetExecutionTime("Run", timings);
  std::cout << "Run(exec) = " << timings[0] << " ms" << std::endl;
  for(uint32_t v = 0; v < NN_VARIANTS; v++)
    std::cout << "out[0][" << v << "] = " << out[v].x << " " << out[v].y << " " << out[v].z << " " << out[v].w << std::endl;

  std::vector<float> outFlat(out.size()*4);
  for(size_t i = 0; i < out.size(); i++)
    for(int j = 0; j < 4; j++)
      outFlat[i*4+j] = out[i][j];
  JSONLog::write("out", outFlat);
  JSONLog::saveToFile("zout_"+backendName+".json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
