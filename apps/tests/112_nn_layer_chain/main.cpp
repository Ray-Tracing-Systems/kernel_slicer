#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>
#include <cmath>
#include <random>
#include <algorithm>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<NNChain> CreateNNChain_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures NNChain_Generated_ListRequiredDeviceFeatures();
#endif

static std::vector<float> Flatten(const std::vector<float4>& a_data)
{
  std::vector<float> res(a_data.size()*4);
  for(size_t i = 0; i < a_data.size(); i++)
    for(int j = 0; j < 4; j++)
      res[i*4+j] = a_data[i][j];
  return res;
}

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif
  ArgParser args(argc, argv);
  const bool     bench  = args.hasOption("--bench");                                  // print median time of every function
  const uint32_t SIZE   = args.getOptionValue<int>("--size", bench ? 4*1024*1024 : 100000);
  const int      RUNS   = args.getOptionValue<int>("--runs", bench ? 10 : 1);

  std::mt19937 gen(777);
  std::uniform_real_distribution<float> distIn(-1.0f, 1.0f);
  std::uniform_int_distribution<uint32_t> distIdx(0, NN_OUTPUT_DIM-1);
  std::vector<float>           input(SIZE*NN_INPUT_DIM);
  std::vector<LiteMath::uint4> indices(SIZE);
  for(auto& x : input) x = distIn(gen);
  for(uint32_t i = 0; i < SIZE; i++)
    indices[i] = LiteMath::uint4(distIdx(gen), distIdx(gen), distIdx(gen), distIdx(gen));

  std::shared_ptr<NNChain> pImpl = nullptr;

  bool onGPU = args.hasOption("--gpu");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;
  #ifdef USE_VULKAN
  if(onGPU)
  {
    unsigned int a_preferredDeviceId = args.getOptionValue<int>("--gpu_id", 0);
    auto features = NNChain_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, a_preferredDeviceId);
    pImpl         = CreateNNChain_Generated(ctx, SIZE);
  }
  else
  #endif
    pImpl = std::make_shared<NNChain>();

  std::string backendName = onGPU ? "gpu" : "cpu";

  // the same random network as in test 104
  const uint32_t dims[NN_LAYERS+1] = {NN_INPUT_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, NN_OUTPUT_DIM};
  {
    std::vector<float> matrices[NN_LAYERS], biases[NN_LAYERS];
    const float* pMatrices[NN_LAYERS];
    const float* pBiases[NN_LAYERS];
    for(uint32_t layer = 0; layer < NN_LAYERS; layer++)
    {
      const float scale = 1.0f/std::sqrt(float(dims[layer]));
      std::uniform_real_distribution<float> dist(-scale, scale);
      matrices[layer].resize(dims[layer]*dims[layer+1]);
      biases[layer].resize(dims[layer+1]);
      for(auto& w : matrices[layer]) w = 2.0f*dist(gen);
      for(auto& b : biases[layer])   b = dist(gen);
      pMatrices[layer] = matrices[layer].data();
      pBiases[layer]   = biases[layer].data();
    }
    pImpl->SetNetwork(pMatrices, pBiases);
  }

  pImpl->CommitDeviceData();

  std::vector<float4> outMLP4(SIZE), outChain(SIZE);
  std::vector<float>  timesMLP4, timesChain;
  for(int run = 0; run < RUNS; run++)
  {
    float timings[4] = {0,0,0,0};
    pImpl->RunMLP4(input.data(), indices.data(), outMLP4.data(), SIZE);
    pImpl->GetExecutionTime("RunMLP4", timings);
    timesMLP4.push_back(timings[0]);
    pImpl->RunChainFloat(input.data(), indices.data(), outChain.data(), SIZE);
    pImpl->GetExecutionTime("RunChainFloat", timings);
    timesChain.push_back(timings[0]);
  }

  auto median = [](std::vector<float> a_times) { std::sort(a_times.begin(), a_times.end()); return a_times[a_times.size()/2]; };
  std::cout << "RunMLP4(exec)       = " << median(timesMLP4)  << " ms (median of " << RUNS << ")" << std::endl;
  std::cout << "RunChainFloat(exec) = " << median(timesChain) << " ms (median of " << RUNS << ")" << std::endl;

  // the chain uses LeakyReLU in float (the slope is not rounded to fp16), so it is close to MLP4, but not bitwise equal
  float maxDiff = 0.0f;
  for(uint32_t i = 0; i < SIZE; i++)
    for(int j = 0; j < 4; j++)
      maxDiff = std::max(maxDiff, std::abs(outMLP4[i][j] - outChain[i][j]));
  std::cout << "max |MLP4 - ChainFloat| = " << maxDiff << std::endl;

  if(!bench)
  {
    JSONLog::write("mlp4",  Flatten(outMLP4));
    JSONLog::write("chain", Flatten(outChain));
    JSONLog::saveToFile("zout_"+backendName+".json");
  }

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
