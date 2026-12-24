#ifndef KSLICER_TEMPLATE_RENDERING_H
#define KSLICER_TEMPLATE_RENDERING_H

#include <iostream>
#include <string>

#include "kslicer.h"

namespace kslicer
{
  nlohmann::json PrepareJsonForAllCPP(const MainClassInfo& a_classInfo, const clang::CompilerInstance& compiler,
                                      const std::vector<MainFuncInfo>& a_methodsToGenerate, const std::vector<kslicer::DeclInClass>& usedDecl,
                                      const std::string& a_genIncude, 
                                      const uint32_t threadsOrder[3],
                                      const std::string& a_composImplName, 
                                      const nlohmann::json& uboJson, 
                                      const TextGenSettings& a_settings,
                                      const IntersectionShader2& a_foundIS2);

  nlohmann::json PrepareJsonForKernels(MainClassInfo& a_classInfo,
                                       const std::vector<kslicer::FuncData>& usedFunctions,
                                       const std::vector<kslicer::DeclInClass>& usedDecl,
                                       const clang::CompilerInstance& compiler,
                                       const uint32_t    threadsOrder[3],
                                       const nlohmann::json& uboJson,
                                       const nlohmann::json& kernelOptions,
                                       const std::vector<std::string>& usedDefines,
                                       const TextGenSettings& a_settings);

  /// graphics pipeline (graphics_pipeline.cpp): fields of vertex and pixel shaders in kernel json ('IsGraphics' is false for other kernels)
  void AddGraphicsToKernelJson(nlohmann::json& a_kernelJson, const KernelInfo& a_kernel, const MainClassInfo& a_classInfo);
  void AddGraphicsToISPCJson(nlohmann::json& a_kernelsJson, const MainClassInfo& a_classInfo); ///<! draws for ISPC: 'GPDrawsISPC', see graphics_pipeline.cpp
  void AddGraphicsToCUDAJson(nlohmann::json& a_json, const MainClassInfo& a_classInfo);        ///<! draws for CUDA: 'GPDrawsCUDA', see graphics_pipeline.cpp

  /// graphics pipeline (graphics_pipeline.cpp): pipelines and draws for host code templates
  void AddGraphicsToHostJson(nlohmann::json& a_hostJson, const MainClassInfo& a_classInfo);
  nlohmann::json GraphicsIndirectDrawsJson(const MainClassInfo& a_classInfo); ///<! 'GPIndirectDraws' for update shader of indirect draws, see graphics_pipeline.cpp

  nlohmann::json PrepareUBOJson(MainClassInfo& a_classInfo,
                                const std::vector<kslicer::DataMemberInfo>& a_dataMembers,
                                const clang::CompilerInstance& compiler,
                                const TextGenSettings& a_settings);

  void ApplyJsonToTemplate(const std::filesystem::path& a_declTemplateFilePath, const std::filesystem::path& a_suffix, const nlohmann::json& a_data);

  nlohmann::json PutHierarchyToJson(const kslicer::MainClassInfo::VFHHierarchy& h, 
                                    const clang::CompilerInstance& compiler,
                                    const MainClassInfo& a_classInfo,
                                    size_t& fnGroupOffset);

  nlohmann::json PutHierarchiesDataToJson(const kslicer::umap<std::string, kslicer::MainClassInfo::VFHHierarchy>& hierarchies,
                                          const clang::CompilerInstance& compiler,
                                          const MainClassInfo& a_classInfo);

  nlohmann::json ListCallableStructures(const kslicer::umap<std::string, kslicer::MainClassInfo::VFHHierarchy>& hierarchies,
                                        const clang::CompilerInstance& compiler,
                                        const MainClassInfo& a_classInfo, 
                                        uint32_t& a_totalShaders);                                         

  nlohmann::json FindIntersectionHierarchy(nlohmann::json a_hierarchies);

  nlohmann::json GetOriginalKernelJson(const KernelInfo& k, const MainClassInfo& a_classInfo);

  std::vector<std::pair<std::string, std::string> > SortByKeysByLen(const kslicer::umap<std::string, std::string>& a_map);
}

#endif