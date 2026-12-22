#include <iostream>
#include <vector>
#include <memory>
#include <cstdint>

#include "test_class.h"
#include "ArgParser.h"
#define JSON_LOG_IMPLEMENTATION
#include "JSONLog.hpp"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<StructLayouts> CreateStructLayouts_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures StructLayouts_Generated_ListRequiredDeviceFeatures();
#endif
#if defined(USE_CUDA)
std::shared_ptr<StructLayouts> CreateStructLayouts_Generated();
#endif
#ifdef USE_ISPC
std::shared_ptr<StructLayouts> CreateStructLayouts_ISPC();
#endif

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  ArgParser args(argc, argv);
  const bool onGPU  = args.hasOption("--gpu");
  const bool onISPC = args.hasOption("--ispc");
  if(args.hasOption("--validation"))
    enableValidationLayers = true;

  const uint32_t SIZE = 1000;
  std::vector<Sample> samples(SIZE);
  for(uint32_t i = 0; i < SIZE; i++)
  {
    const float f = float(i % 37);
    samples[i].weight = 0.5f + 0.125f*f;
    samples[i].uv     = float2(0.01f*f, 1.0f - 0.02f*f);
    samples[i].normal = float3(f, 1.0f, -0.5f*f);
    samples[i].id     = i*13;
  }
  std::vector<Record> records(SIZE);

  std::shared_ptr<StructLayouts> pImpl = nullptr;
  #if defined(USE_CUDA)
  if(onGPU)
    pImpl = CreateStructLayouts_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = StructLayouts_Generated_ListRequiredDeviceFeatures();
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, args.getOptionValue<int>("--gpu_id", 0));
    pImpl         = CreateStructLayouts_Generated(ctx, SIZE);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateStructLayouts_ISPC();
  else
  #endif
    pImpl = std::make_shared<StructLayouts>();

  pImpl->CommitDeviceData();
  pImpl->Process(samples.data(), records.data(), SIZE);

  std::vector<float> out; // all fields of all records
  out.reserve(SIZE*17);
  for(const auto& r : records)
  {
    const float values[17] = { r.src.weight, r.src.uv.x, r.src.uv.y, r.src.normal.x, r.src.normal.y, r.src.normal.z, float(r.src.id),
                               r.scale, r.light.intensity, r.light.color.x, r.light.color.y, r.light.color.z, r.light.color.w,
                               r.light.size.x, r.light.size.y, r.light.pos.x, r.light.pos.y + r.light.pos.z };
    out.insert(out.end(), values, values + 17);
  }
  std::cout << "sizeof(Light) = " << sizeof(Light) << ", sizeof(Sample) = " << sizeof(Sample) << ", sizeof(Record) = " << sizeof(Record) << std::endl;
  std::cout << "out[17..33] = ";
  for(int k = 17; k < 34; k++)
    std::cout << out[k] << " ";
  std::cout << std::endl;

  const std::string backendName = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");
  JSONLog::write("out", out);
  JSONLog::saveToFile("zout_" + backendName + ".json");

  pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif
  return 0;
}
