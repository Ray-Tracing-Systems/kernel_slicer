#include <iostream>
#include <fstream>
#include <memory>
#include <vector>
#include <string>
#include <chrono>
#include <cstdio>

#include "Image2d.h"
#include "ArgParser.h"
#include "flying.h"

#ifdef USE_VULKAN
#include "vk_context.h"
std::shared_ptr<FlyingRender> CreateFlyingRender_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures FlyingRender_Generated_ListRequiredDeviceFeatures();
#endif
#ifdef USE_ISPC
std::shared_ptr<FlyingRender> CreateFlyingRender_ISPC();
#endif
#ifdef USE_CUDA
std::shared_ptr<FlyingRender> CreateFlyingRender_Generated();
#endif

// usage: testapp [--gpu | --ispc] [--test] [--width W] [--height H] [--frames N] [--fps F] [--out_dir DIR] [--scene file.xml]
// renders N frames of the animation (time of frame k is k/F seconds), saves the last one to zout_<cpu|gpu|ispc>.bmp;
// '--out_dir DIR' also saves every frame to DIR/frame_NNNN.bmp and the time of every frame to DIR/frame_times.txt
// (milliseconds of UpdateFrame and Render, the frame is copied back to the host in Render)
//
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
  const bool isTest = args.hasOption("--test");
  const int  WIDTH  = args.getOptionValue<int>("--width",  isTest ? 512 : 1280);
  const int  HEIGHT = args.getOptionValue<int>("--height", isTest ? 512 : 720);
  const int  FRAMES = args.getOptionValue<int>("--frames", isTest ? 3 : 10);
  const float FPS   = args.getOptionValue<float>("--fps", isTest ? 0.5f : 30.0f); // test: frames at 0, 2 and 4 seconds
  const std::string outDir = args.getOptionValue<std::string>("--out_dir", "");
  const std::string scenePath = args.getOptionValue<std::string>("--scene", "../resources/msu-graphics-group/scenes/01_simple_scenes/instanced_objects.xml");

  std::shared_ptr<FlyingRender> pImpl = nullptr;
  #ifdef USE_CUDA
  if(onGPU)
    pImpl = CreateFlyingRender_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = FlyingRender_Generated_ListRequiredDeviceFeatures(); // ray queries; Vulkan 1.3 with '-gp_dynamic_rendering 1'
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, args.getOptionValue<int>("--gpu_id", 0));
    pImpl         = CreateFlyingRender_Generated(ctx, WIDTH*HEIGHT);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreateFlyingRender_ISPC();
  else
  #endif
    pImpl = std::make_shared<FlyingRender>();

  if(!pImpl->LoadScene(scenePath.c_str()))
    return -1;
  pImpl->SetViewport(WIDTH, HEIGHT);
  pImpl->CommitDeviceData();

  std::vector<uint32_t> pixels(WIDTH*HEIGHT);
  std::ofstream timesFile;
  if(!outDir.empty())
    timesFile.open(outDir + "/frame_times.txt");
  double totalMs = 0.0;
  for(int frame = 0; frame < FRAMES; frame++)
  {
    const auto start = std::chrono::high_resolution_clock::now();
    pImpl->UpdateFrame(float(frame)/FPS);
    pImpl->Render(WIDTH, HEIGHT, pixels.data());
    const float ms = std::chrono::duration<float, std::milli>(std::chrono::high_resolution_clock::now() - start).count();
    if(frame > 0) // the first frame also warms up
      totalMs += ms;

    float timings[4];
    pImpl->GetExecutionTime("Render", timings);
    std::cout << "frame " << frame << ": " << ms << " ms, Render(exec) = " << timings[0] << " ms" << std::endl;
    if(!outDir.empty())
    {
      char name[64];
      std::snprintf(name, sizeof(name), "/frame_%04d.bmp", frame);
      LiteImage::Image2D<uint32_t> image(WIDTH, HEIGHT, pixels.data());
      LiteImage::SaveImage((outDir + name).c_str(), image);
      timesFile << frame << " " << ms << std::endl;
    }
  }
  if(FRAMES > 1)
    std::cout << "average frame time: " << totalMs/double(FRAMES - 1) << " ms (" << 1000.0*double(FRAMES - 1)/totalMs << " FPS)" << std::endl;

  LiteImage::Image2D<uint32_t> image(WIDTH, HEIGHT, pixels.data());
  LiteImage::SaveImage(onGPU ? "zout_gpu.bmp" : (onISPC ? "zout_ispc.bmp" : "zout_cpu.bmp"), image);

  pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif
  return 0;
}
