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
#if defined(USE_CUDA)
std::shared_ptr<NNChain> CreateNNChain_Generated();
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
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateNNChain_Generated();
  else
  #endif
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

  typedef void (NNChain::*RunFunc)(const float*, const uint4*, float4*, uint32_t);
  struct Variant { const char* name; RunFunc func; std::vector<float4> out; std::vector<float> times; };
  std::vector<Variant> variants = { {"RunMLP4",          &NNChain::RunMLP4},
                                    {"RunChainFloat",    &NNChain::RunChainFloat},
                                    {"RunChainLib",      &NNChain::RunChainLib},
                                    {"RunChainOffs",     &NNChain::RunChainOffs},
                                    {"RunChainMixed",    &NNChain::RunChainMixed},
                                    {"RunChainHelper",   &NNChain::RunChainHelper},
                                    {"RunChainFallback", &NNChain::RunChainFallback},
                                    {"RunChainReLU",     &NNChain::RunChainReLU} };
  for(auto& v : variants)
    v.out.resize(SIZE);

  for(int run = 0; run < RUNS; run++)
  {
    for(auto& v : variants)
    {
      float timings[4] = {0,0,0,0};
      ((*pImpl).*(v.func))(input.data(), indices.data(), v.out.data(), SIZE);
      pImpl->GetExecutionTime(v.name, timings);
      v.times.push_back(timings[0]);
    }
  }

  auto median = [](std::vector<float> a_times) { std::sort(a_times.begin(), a_times.end()); return a_times[a_times.size()/2]; };
  for(const auto& v : variants)
    std::cout << v.name << "(exec) = " << median(v.times) << " ms (median of " << RUNS << ")" << std::endl;

  // 'LiteNN::LeakyReLU' rounds as cooperative vectors do, so these chains must be bitwise equal to MLP4 on CPU and on GPU;
  // ChainFloat does not round the result of LeakyReLU, so it is only close to MLP4
  auto compare = [&](size_t a_id, size_t b_id)
  {
    uint32_t different = 0;
    float    maxDiff   = 0.0f;
    for(uint32_t i = 0; i < SIZE; i++)
      for(int j = 0; j < 4; j++)
      {
        const float x = variants[a_id].out[i][j], y = variants[b_id].out[i][j];
        different += (x != y) ? 1 : 0;
        maxDiff    = std::max(maxDiff, std::abs(x - y));
      }
    std::cout << variants[a_id].name << " vs " << variants[b_id].name << ": " << (different == 0 ? "bitwise equal" : "DIFFERENT") 
              << " (" << different << " values, max diff = " << maxDiff << ")" << std::endl;
  };
  for(size_t id : {2, 3, 4, 5})
    compare(id, 0);
  compare(1, 0);

  if(!bench)
  {
    for(const auto& v : variants)
      JSONLog::write(v.name, Flatten(v.out));
    JSONLog::saveToFile("zout_"+backendName+".json");
  }

  pImpl = nullptr;
  #ifdef USE_VULKAN
  vk_utils::globalContextDestroy();
  #endif
  return 0;
}
