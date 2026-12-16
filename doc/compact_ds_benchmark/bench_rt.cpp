// Benchmark of real-time modes of HydraCore3 GPU (DefferedShading_V1_generated / _swrt) for '-compact_ds' evaluation.
// For every mode: record command buffer once, execute it 'frames' times per series, report median time of a frame over series.
//
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <memory>

#include "utils/misc/imageutils.h"
#include "integrator_pt.h"
#include "deffered/deffered.h"
#include "ArgParser.h"
#include "vk_context.h"
#include "vk_utils.h"
#include "deffered/DefferedShading_V1_generated.h"
#include "deffered/DefferedShading_V1_generated_swrt.h"

using namespace LiteMath;
vk_utils::VulkanDeviceFeatures DefferedShading_V1_generated_ListRequiredDeviceFeatures();
vk_utils::VulkanDeviceFeatures DefferedShading_V1_generated_swrt_ListRequiredDeviceFeatures();

struct Mode
{
  std::string name;
  int  kind;          // 0: EvalDirectLightBlock, 1: CastSingleRay+FillLightBuffer, 2: PathTrace, 3: RenderIrradianceMap
  bool raster;
  bool shadows;
  bool stochastic;
  bool indirect;
  float denoise;
};

static bool g_detWarmup = false; // fixed number of warm-up frames: the same state of random generators in all variants

static void ClearBuffer(VkBuffer a_buf, size_t a_size)
{
  auto ctx = vk_utils::globalContextGet();
  VkCommandBuffer cmd = vk_utils::createCommandBuffer(ctx.device, ctx.commandPool);
  VkCommandBufferBeginInfo bi = {};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(cmd, &bi);
  vkCmdFillBuffer(cmd, a_buf, 0, a_size, 0u);
  vkEndCommandBuffer(cmd);
  vk_utils::executeCommandBufferNow(cmd, ctx.computeQueue, ctx.device);
  vkFreeCommandBuffers(ctx.device, ctx.commandPool, 1, &cmd);
}

template<class T>
static void RunAll(std::shared_ptr<T> pObj, int W, int H, int frames, int series, const std::string& outPrefix,
                   const std::vector<Mode>& modes, bool hasIrrMap, std::ofstream& csv, const std::string& tag)
{
  auto ctx = vk_utils::globalContextGet();
  const int CH = 4;
  VkBuffer fb = vk_utils::createBuffer(ctx.device, size_t(W)*H*CH*sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
  VkDeviceMemory fbMem = vk_utils::allocateAndBindWithPadding(ctx.device, ctx.physicalDevice, {fb});

  pObj->SetVulkanInOutFor_CastSingleRay(fb, 0);
  pObj->SetVulkanInOutFor_EvalDirectLightBlock(fb, 0);
  pObj->SetVulkanInOutFor_PathTrace(fb, 0);
  pObj->SetVulkanInOutFor_ClearViewport(fb, 0);
  pObj->SetVulkanInOutFor_FillLightBuffer(fb, 0);
  pObj->SetVulkanInOutFor_RenderIrradianceMap(fb, 0);

  std::vector<float> image(size_t(W)*H*CH);
  VkCommandBuffer cmd = vk_utils::createCommandBuffer(ctx.device, ctx.commandPool);

  bool firstMode = true;
  for(const auto& m : modes)
  {
    if(m.kind == 3 && !hasIrrMap)
      continue;
    pObj->SetUseRasterization(m.raster);
    pObj->SetUseShadows(m.shadows);
    pObj->m_lightTraversalMode = m.stochastic ? LIGHT_TRAVERSAL_MODE_STOCHASTIC : LIGHT_TRAVERSAL_MODE_FULL;
    pObj->SetIndirectLightingEnabled(m.indirect);
    pObj->SetDenoisingStrength(m.denoise);
    pObj->SetMaxSamplesPerPixel(1);
    pObj->SetDirectLightAccum(false);
    pObj->SetIntegratorType(Integrator::INTEGRATOR_MIS_PT);
    pObj->m_frameIndex = 1;
    pObj->UpdateMembersPlainData();

    // clear frame buffer (accumulating methods add to it)
    ClearBuffer(fb, size_t(W)*H*CH*sizeof(float));

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    if(m.kind == 0)
      pObj->EvalDirectLightBlockCmd(cmd, W*H, CH, nullptr, 1);
    else if(m.kind == 1)
    {
      pObj->CastSingleRayCmd(cmd, W*H, nullptr);
      pObj->FillLightBufferCmd(cmd, W*H, CH, nullptr);
    }
    else if(m.kind == 2)
      pObj->PathTraceCmd(cmd, W*H, CH, nullptr);
    else if(m.kind == 3)
      pObj->RenderIrradianceMapCmd(cmd, W*H, CH, nullptr, 2.5f);
    vkEndCommandBuffer(cmd);

    {
      auto w0 = std::chrono::high_resolution_clock::now();
      const double warmMs = firstMode ? 3000.0 : 300.0; // the first mode also brings GPU clocks up
      int i = 0;
      while(i < 3 || (!g_detWarmup && std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::high_resolution_clock::now() - w0).count() < warmMs))
      {
        vk_utils::executeCommandBufferNow(cmd, ctx.computeQueue, ctx.device);
        i++;
      }
      firstMode = false;
    }

    std::vector<double> perFrame;
    for(int s=0;s<series;s++)
    {
      auto t0 = std::chrono::high_resolution_clock::now();
      for(int i=0;i<frames;i++)
        vk_utils::executeCommandBufferNow(cmd, ctx.computeQueue, ctx.device);
      auto t1 = std::chrono::high_resolution_clock::now();
      perFrame.push_back(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count()/1000.0/frames);
    }
    std::vector<double> sorted = perFrame;
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[sorted.size()/2];
    std::cout << "[bench] " << tag << " " << m.name << ": median " << med << " ms/frame (min " << sorted.front() << ", max " << sorted.back() << ")" << std::endl;
    csv << tag << "," << m.name << "," << med << "," << sorted.front() << "," << sorted.back();
    for(auto t : perFrame) csv << "," << t;
    csv << std::endl;

    // deterministic image for comparison of variants: clear and render exactly 'compareFrames' frames
    const int compareFrames = (m.kind == 2) ? 16 : 4;
    ClearBuffer(fb, size_t(W)*H*CH*sizeof(float));
    for(int i=0;i<compareFrames;i++)
      vk_utils::executeCommandBufferNow(cmd, ctx.computeQueue, ctx.device);
    ctx.pCopyHelper->ReadBuffer(fb, 0, image.data(), image.size()*sizeof(float));
    const std::string base = outPrefix + "_" + tag + "_" + m.name;
    std::ofstream fout(base + ".bin", std::ios::binary);
    fout.write((const char*)image.data(), image.size()*sizeof(float));
    fout.close();
    const float norm = (m.kind == 2) ? 1.0f/float(compareFrames) : 1.0f;
    SaveImage4fByExtension(image.data(), W, H, CH, (base + ".png").c_str(), norm, 2.4f);
  }

  vkFreeCommandBuffers(ctx.device, ctx.commandPool, 1, &cmd);
  vkDestroyBuffer(ctx.device, fb, nullptr);
  vkFreeMemory(ctx.device, fbMem, nullptr);
}

int main(int argc, const char** argv)
{
  ArgParser args(argc, argv);
  const std::string scenePath = args.getOptionValue<std::string>("-in");
  const std::string sceneDir  = args.getOptionValue<std::string>("-scn_dir", std::string(""));
  const std::string outPrefix = args.getOptionValue<std::string>("-out", std::string("z_bench"));
  const std::string csvPath   = args.getOptionValue<std::string>("-csv", std::string("z_bench.csv"));
  const std::string tag       = args.getOptionValue<std::string>("-tag", std::string("run"));
  const std::string modesArg  = args.getOptionValue<std::string>("-modes", std::string("all"));
  const std::string irrMapLoad = args.getOptionValue<std::string>("-irrmap_load", std::string(""));
  const int  frames = args.getOptionValue<int>("-frames", 100);
  const int  series = args.getOptionValue<int>("-series", 5);
  const bool useSWRT = args.getOptionValue<int>("-swrt", 0) != 0;
  g_detWarmup = args.getOptionValue<int>("-det", 0) != 0;
  const bool lvtree  = args.getOptionValue<int>("-lvtree", 1) != 0;

  SceneInfo sceneInfo = {};
  auto features = Integrator::PreliminarySceneAnalysis(scenePath.c_str(), sceneDir.c_str(), &sceneInfo);
  int W = args.getOptionValue<int>("-width",  sceneInfo.width);
  int H = args.getOptionValue<int>("-height", sceneInfo.height);

  std::vector<Mode> allModes = {
    {"raster_direct",      0, true,  false, false, false, 0.0f},
    {"raster_shadows",     0, true,  true,  false, false, 0.0f},
    {"raster_stochastic",  0, true,  true,  true,  false, 0.0f},
    {"raster_stoch_dn",    0, true,  true,  true,  false, 0.6f},
    {"raster_apt2",        0, true,  true,  true,  true,  0.0f},
    {"rt_direct",          0, false, false, false, false, 0.0f},
    {"rt_shadows",         0, false, true,  false, false, 0.0f},
    {"rt_stochastic",      0, false, true,  true,  false, 0.0f},
    {"rt_apt2",            0, false, true,  true,  true,  0.0f},
    {"raycast",            1, false, false, false, false, 0.0f},
    {"pathtrace",          2, false, false, false, false, 0.0f},
    {"irrmap",             3, true,  false, false, false, 0.0f},
  };
  std::vector<Mode> modes;
  for(const auto& m : allModes)
    if(modesArg == "all" || ("," + modesArg + ",").find("," + m.name + ",") != std::string::npos)
      modes.push_back(m);

  vk_utils::VulkanDeviceFeatures deviceFeatures = useSWRT ? DefferedShading_V1_generated_swrt_ListRequiredDeviceFeatures()
                                                          : DefferedShading_V1_generated_ListRequiredDeviceFeatures();
  deviceFeatures.memForBuffers += size_t(W)*H*4*sizeof(float) + 16*1024*1024;
  auto ctx = vk_utils::globalContextInit(deviceFeatures, args.getOptionValue<int>("-validate", 0) != 0, args.getOptionValue<int>("-gpu_id", 0));

  std::ofstream csv(csvPath, std::ios::app);

  auto Setup = [&](auto pObj) {
    pObj->SetResourcesDir("deffered");
    pObj->SetVulkanContext(ctx);
    pObj->InitVulkanObjects(ctx.device, ctx.physicalDevice, W*H);
    pObj->SetLightSamplingFlags(lvtree ? LS_FLAG_ENABLE_LVTREE : 0);
    pObj->SetSpectralMode(sceneInfo.spectral);
    pObj->SetFrameBufferSize(W, H);
    pObj->SetViewport(0, 0, W, H);
    auto t0 = std::chrono::high_resolution_clock::now();
    static_cast<Integrator*>(pObj.get())->LoadScene(scenePath.c_str(), sceneDir.c_str());
    if(irrMapLoad != "" && !pObj->IrrMapLoadState(irrMapLoad.c_str()))
      std::cout << "[bench]: can't load irradiance map " << irrMapLoad << std::endl;
    pObj->CommitDeviceData();
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "[bench]: scene loaded and committed for " << std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count() << " ms" << std::endl;
    RunAll(pObj, W, H, frames, series, outPrefix, modes, irrMapLoad != "", csv, tag);
  };

  if(useSWRT)
  {
    Integrator::UseSoftRT = true;
    Setup(std::make_shared<DefferedShading_V1_generated_swrt>(W*H, features));
  }
  else
    Setup(std::make_shared<DefferedShading_V1_generated>(W*H, features));

  csv.close();
  ctx = vk_utils::VulkanContext(); // release copy helpers before the device is destroyed
  vk_utils::globalContextDestroy();
  return 0;
}
