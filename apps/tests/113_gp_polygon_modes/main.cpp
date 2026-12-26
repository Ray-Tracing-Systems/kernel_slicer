#include <iostream>
#include <memory>
#include <vector>
#include <cstdlib>

#include "Image2d.h"
#include "ArgParser.h"
#include "test_class.h"

#ifdef USE_VULKAN
#include "vk_context.h"
#include "PolygonModesRender_generated.h"
std::shared_ptr<PolygonModesRender> CreatePolygonModesRender_Generated(vk_utils::VulkanContext a_ctx, size_t a_maxThreadsGenerated);
vk_utils::VulkanDeviceFeatures PolygonModesRender_Generated_ListRequiredDeviceFeatures();
#endif
#ifdef USE_ISPC
std::shared_ptr<PolygonModesRender> CreatePolygonModesRender_ISPC();
#endif
#ifdef USE_CUDA
std::shared_ptr<PolygonModesRender> CreatePolygonModesRender_Generated();
#endif

static size_t CountColor(const std::vector<uint32_t>& a_image, uint32_t a_color)
{
  size_t count = 0;
  for(auto pixel : a_image)
    count += (pixel == a_color) ? 1 : 0;
  return count;
}

static size_t CountMismatches(const std::vector<uint32_t>& a_expected, const std::vector<uint32_t>& a_actual)
{
  size_t errors = 0;
  for(size_t i = 0; i < a_expected.size(); i++)
    for(int shift = 0; shift < 24; shift += 8)
      if(std::abs(int((a_expected[i] >> shift) & 255) - int((a_actual[i] >> shift) & 255)) > 3)
      { errors++; break; }
  return errors;
}

/// true if a_image has a_color at (x,y) or at one of its 8 neighbours
static bool HasColorNear(const std::vector<uint32_t>& a_image, int a_width, int a_height, int x, int y, uint32_t a_color)
{
  for(int dy = -1; dy <= 1; dy++)
    for(int dx = -1; dx <= 1; dx++)
      if(x + dx >= 0 && x + dx < a_width && y + dy >= 0 && y + dy < a_height && a_image[(y + dy)*a_width + x + dx] == a_color)
        return true;
  return false;
}

/// a_exact == false is for lines: they are rasterized by different rules on CPU and GPU (DDA in LiteRS, implementation dependent in Vulkan),
/// so every drawn pixel must only have a pixel of the same color within one pixel in the other image
static bool CompareWithReference(const char* a_what, const std::vector<uint32_t>& a_expected, const std::vector<uint32_t>& a_actual,
                                 int a_width, int a_height, bool a_exact)
{
  const size_t drawn = a_expected.size() - CountColor(a_expected, 0);
  size_t errors = 0;
  if(a_exact)
    errors = CountMismatches(a_expected, a_actual);
  else
  {
    for(int y = 0; y < a_height; y++)
    {
      for(int x = 0; x < a_width; x++)
      {
        const uint32_t e = a_expected[y*a_width + x];
        const uint32_t a = a_actual  [y*a_width + x];
        if(e != 0 && !HasColorNear(a_actual,   a_width, a_height, x, y, e)) errors++;
        if(a != 0 && !HasColorNear(a_expected, a_width, a_height, x, y, a)) errors++;
      }
    }
  }
  std::cout << a_what << ": " << errors << " mismatches of " << drawn << " drawn pixels" << std::endl;
  if(drawn == 0 || errors > (a_exact ? drawn/100 : 0))
  {
    std::cerr << a_what << ": too many mismatches" << std::endl;
    return false;
  }
  return true;
}

int main(int argc, const char** argv)
{
  #ifndef NDEBUG
  bool enableValidationLayers = true;
  #else
  bool enableValidationLayers = false;
  #endif

  const int WIDTH  = 256;
  const int HEIGHT = 256;

  ArgParser args(argc, argv);
  const bool onGPU  = args.hasOption("--gpu");
  const bool onISPC = args.hasOption("--ispc");

  std::shared_ptr<PolygonModesRender> pImpl = nullptr;
  #ifdef USE_CUDA
  if(onGPU)
    pImpl = CreatePolygonModesRender_Generated();
  else
  #endif
  #ifdef USE_VULKAN
  if(onGPU)
  {
    auto features = PolygonModesRender_Generated_ListRequiredDeviceFeatures(); // fillModeNonSolid for LINE and POINT
    auto ctx      = vk_utils::globalContextInit(features, enableValidationLayers, args.getOptionValue<int>("--gpu_id", 0));
    pImpl         = CreatePolygonModesRender_Generated(ctx, WIDTH*HEIGHT);
  }
  else
  #endif
  #ifdef USE_ISPC
  if(onISPC)
    pImpl = CreatePolygonModesRender_ISPC();
  else
  #endif
    pImpl = std::make_shared<PolygonModesRender>();

  pImpl->SetViewport(WIDTH, HEIGHT);
  pImpl->CommitDeviceData();

  std::vector<uint32_t> lines(WIDTH*HEIGHT), points(WIDTH*HEIGHT);
  pImpl->Render(WIDTH, HEIGHT, lines.data(), points.data());

  float timings[4];
  pImpl->GetExecutionTime("Render", timings);
  std::cout << "Render(exec) = " << timings[0] << " ms" << std::endl;

  const char* tag = onGPU ? "gpu" : (onISPC ? "ispc" : "cpu");
  LiteImage::SaveImage((std::string("z_lines_") + tag + ".bmp").c_str(),     LiteImage::Image2D<uint32_t>(WIDTH, HEIGHT, lines.data())); // differs between rasterizers: checked below
  LiteImage::SaveImage((std::string("zout_") + tag + "_points.bmp").c_str(), LiteImage::Image2D<uint32_t>(WIDTH, HEIGHT, points.data()));

  // the same checks for every implementation: 12 vertices are 12 pixels, the yellow triangle is culled in the line pipeline
  const uint32_t RED = 0x0000FF, YELLOW = 0x00FFFF;
  const size_t pointPixels = points.size() - CountColor(points, 0);
  std::cout << "points: " << pointPixels << " pixels, lines: " << CountColor(lines, RED) << " red and " << CountColor(lines, YELLOW) << " yellow pixels" << std::endl;
  if(pointPixels != 12 || CountColor(points, YELLOW) != 3 || CountColor(lines, RED) < 100 || CountColor(lines, YELLOW) != 0)
  {
    std::cerr << "wrong image" << std::endl;
    return 1;
  }

  #ifdef USE_VULKAN
  if(onGPU)
  {
    PolygonModesRender reference;
    reference.SetViewport(WIDTH, HEIGHT);
    std::vector<uint32_t> expectedLines(WIDTH*HEIGHT), expectedPoints(WIDTH*HEIGHT);
    reference.Render(WIDTH, HEIGHT, expectedLines.data(), expectedPoints.data());
    if(!CompareWithReference("lines", expectedLines, lines, WIDTH, HEIGHT, false) || !CompareWithReference("points", expectedPoints, points, WIDTH, HEIGHT, true))
      return 1;

    // polygon mode is baked into Vulkan pipelines: ResizeGraphicsTargets() recreates them when it changes
    auto pGenerated = std::dynamic_pointer_cast<PolygonModesRender_Generated>(pImpl);
    const LiteRS::PolygonMode modes[2] = { LiteRS::PolygonMode::FILL, LiteRS::PolygonMode::LINE };
    for(auto mode : modes)
    {
      pImpl->SetLineMode(mode);
      pGenerated->ResizeGraphicsTargets();
      pImpl->Render(WIDTH, HEIGHT, lines.data(), points.data());
      reference.SetLineMode(mode);
      reference.Render(WIDTH, HEIGHT, expectedLines.data(), expectedPoints.data());
      const bool fill = (mode == LiteRS::PolygonMode::FILL);
      if(!CompareWithReference(fill ? "fill after mode change" : "lines after mode change", expectedLines, lines, WIDTH, HEIGHT, fill) ||
         !CompareWithReference("points after mode change", expectedPoints, points, WIDTH, HEIGHT, true))
        return 1;
    }
  }
  #endif

  pImpl = nullptr;
  #ifdef USE_VULKAN
  if(onGPU)
    vk_utils::globalContextDestroy();
  #endif
  return 0;
}
