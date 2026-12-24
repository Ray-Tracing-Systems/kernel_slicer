#include "clang/AST/QualTypeNames.h"
#include "template_rendering.h"
#include "class_gen.h"

#include "clang/AST/RecordLayout.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Rewrite/Frontend/Rewriters.h"
#include "clang/Rewrite/Core/Rewriter.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsuggest-override"
#include <inja.hpp>
#pragma GCC diagnostic pop

#include <algorithm>

#ifdef _WIN32
typedef unsigned int uint;
#endif

// Just for convenience
using namespace inja;
using json = nlohmann::json;


static kslicer::umap<std::string, std::string> MakeMapForKernelsDeclByName(const std::vector<std::string>& kernelsCallCmdDecl)
{
  kslicer::umap<std::string,std::string> kernelDeclByName;
  for(size_t i=0;i<kernelsCallCmdDecl.size();i++)
  {
    std::string kernDecl = kernelsCallCmdDecl[i];
   
    size_t  rbPos = kernDecl.find("Cmd("); 
    if(rbPos != std::string::npos)         // fail when second pass for CPP generation is happed; TODO: fix by making this list only once
    {
      std::string kernName       = kernDecl.substr(0, rbPos);
      kernelDeclByName[kernName] = kernDecl;
    }
  }
  return kernelDeclByName;
}

static inline size_t AlignedSize(const size_t a_size)
{
  size_t currSize = 4;
  while(a_size > currSize)
    currSize = currSize*2;
  return currSize;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

struct DSTextureAccess
{
  std::string accessLayout;
  std::string accessDSType;
  std::string SamplerName;
};

typedef typename kslicer::umap<std::string, kslicer::TEX_ACCESS>::const_iterator FlagsPointerType;
typedef typename kslicer::umap<std::string, std::string>::const_iterator         SamplerPointerType;

kslicer::SHADER_TEX kslicer::ShaderTextureKind(const KernelInfo& a_kernel, const kslicer::umap<std::string, TEX_ACCESS>& a_flags, const std::string& a_name)
{
  const auto pFlags = a_flags.find(a_name);
  const int  flags  = (pFlags == a_flags.end()) ? 0 : int(pFlags->second);
  if(flags & int(TEX_ACCESS::TEX_ACCESS_WRITE))
    return SHADER_TEX::STORAGE;
  if((flags & int(TEX_ACCESS::TEX_ACCESS_SAMPLE)) || a_kernel.texAccessSampler.find(a_name) != a_kernel.texAccessSampler.end())
    return SHADER_TEX::COMBINED;
  return SHADER_TEX::SAMPLED;
}

std::string kslicer::TextureDescriptorType(SHADER_TEX a_kind)
{
  switch(a_kind)
  {
    case SHADER_TEX::STORAGE:  return "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
    case SHADER_TEX::COMBINED: return "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
    default:                  return "VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE";
  };
}

std::string kslicer::SlangTexelType(const std::string& a_dataTypeRewritten, SHADER_TEX a_kind)
{
  const bool isUint = (a_dataTypeRewritten == "uint" || a_dataTypeRewritten == "uint32_t" || a_dataTypeRewritten == "unsigned int");
  if(isUint)
    return (a_kind == SHADER_TEX::COMBINED) ? "float4" : "uint"; // sampled 'Image2D<uint32_t>' is RGBA8_UNORM
  if(a_dataTypeRewritten == "uint4")
    return "uint4"; // raw integer attachments must not undergo float conversion on load
  if(a_dataTypeRewritten == "float" || a_dataTypeRewritten == "float2" || a_dataTypeRewritten == "float4")
    return a_dataTypeRewritten;
  return "float4";
}

std::string kslicer::ImageElemTypeISPC(const std::string& a_dataTypeRewritten)
{
  if(a_dataTypeRewritten == "uint" || a_dataTypeRewritten == "uint32_t" || a_dataTypeRewritten == "unsigned int" || a_dataTypeRewritten == "const uint32_t")
    return "uint";
  std::string res = a_dataTypeRewritten;
  ReplaceFirst(res, "const ", "");
  ReplaceFirst(res, "LiteMath::", "");
  return res;
}

std::string kslicer::TextureMemberVulkanFormat(const DataMemberInfo& a_member, const std::string& a_dataTypeRewritten, bool a_useHalFloat)
{
  const bool isUint  = (a_dataTypeRewritten == "uint" || a_dataTypeRewritten == "uint32_t" || a_dataTypeRewritten == "unsigned int");
  const bool sampled = (int(a_member.tmask) & int(TEX_ACCESS::TEX_ACCESS_SAMPLE)) != 0;
  if(isUint && sampled) // 'Image2D<uint32_t>::sample' on CPU reads RGBA8 colors, linear filtering needs normalized format
    return "VK_FORMAT_R8G8B8A8_UNORM";
  return InferenceVulkanTextureFormatFromTypeName(a_dataTypeRewritten, a_useHalFloat);
}

/// Slang and GLSL declare textures in shaders by kind of access (see kslicer::ShaderTextureKind), descriptor type follows it
static bool TexturesByKind(const kslicer::MainClassInfo& a_classInfo)
{
  return a_classInfo.pShaderCC->Name() == "Slang" || a_classInfo.pShaderCC->Name() == "GLSL";
}

static DSTextureAccess ObtainDSTextureAccessByKind(const kslicer::KernelInfo& kernel, const kslicer::umap<std::string, kslicer::TEX_ACCESS>& a_flags, const std::string& a_name, bool isConstAccess)
{
  const auto pSampler  = kernel.texAccessSampler.find(a_name);
  const auto kind      = kslicer::ShaderTextureKind(kernel, a_flags, a_name);
  DSTextureAccess result;
  result.accessDSType  = kslicer::TextureDescriptorType(kind);
  result.accessLayout  = (isConstAccess && kind != kslicer::SHADER_TEX::STORAGE) ? "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL" : "VK_IMAGE_LAYOUT_GENERAL"; // written images stay in GENERAL
  result.SamplerName   = (kind == kslicer::SHADER_TEX::COMBINED && pSampler != kernel.texAccessSampler.end()) ? std::string("m_vdata.") + pSampler->second : std::string("VK_NULL_HANDLE");
  return result;
}

DSTextureAccess ObtainDSTextureAccess(const kslicer::KernelInfo& kernel, const kslicer::umap<std::string, kslicer::TEX_ACCESS>& a_flags, FlagsPointerType pAccessFlags, 
                                      SamplerPointerType pSampler, bool isConstAccess)
{
  DSTextureAccess result;
  std::string samplerName = (pSampler == kernel.texAccessSampler.end()) ? "VK_NULL_HANDLE" : std::string("m_vdata.") + pSampler->second;
  if(pAccessFlags != a_flags.end())
  {
    result.accessLayout = "VK_IMAGE_LAYOUT_GENERAL";
    result.accessDSType = "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
    result.SamplerName  = samplerName;
    if(pAccessFlags->second == kslicer::TEX_ACCESS::TEX_ACCESS_SAMPLE)
    {
      result.accessLayout = isConstAccess ? "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL" : "VK_IMAGE_LAYOUT_GENERAL";
      result.accessDSType = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
      result.SamplerName  = samplerName;
    }
  }
  else if(isConstAccess)
  {
    result.accessLayout = "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL";
    result.accessDSType = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
    result.SamplerName  = samplerName;
  }
  else
  {
    result.accessLayout = "VK_IMAGE_LAYOUT_GENERAL";
    result.accessDSType = "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
    result.SamplerName  = samplerName;
  }

  return result;
}

DSTextureAccess ObtainDSTextureAccessArg(const kslicer::MainClassInfo& a_classInfo, const kslicer::KernelInfo& kernel, int argId, bool isConstAccess)
{
  std::string argNameInKernel = kernel.args[argId].name;
  const auto pAccessFlags     = kernel.texAccessInArgs.find(argNameInKernel);
  const auto pSampler         = kernel.texAccessSampler.find(argNameInKernel);
  if(TexturesByKind(a_classInfo))
    return ObtainDSTextureAccessByKind(kernel, kernel.texAccessInArgs, argNameInKernel, isConstAccess);
  return ObtainDSTextureAccess(kernel, kernel.texAccessInArgs, pAccessFlags, pSampler, isConstAccess);
}

DSTextureAccess ObtainDSTextureAccessMemb(const kslicer::MainClassInfo& a_classInfo, const kslicer::KernelInfo& kernel, const std::string& varName, bool isConstAccess)
{
  const auto pAccessFlags     = kernel.texAccessInMemb.find(varName);
  const auto pSampler         = kernel.texAccessSampler.find(varName);
  if(TexturesByKind(a_classInfo))
    return ObtainDSTextureAccessByKind(kernel, kernel.texAccessInMemb, varName, isConstAccess);
  return ObtainDSTextureAccess(kernel, kernel.texAccessInMemb, pAccessFlags, pSampler, isConstAccess);
}


std::string kslicer::InferenceVulkanTextureFormatFromTypeName(const std::string& a_typeName, bool a_useHalFloat) // TODO: OMG, please make this with hash tables
{
  if(a_typeName == "uint" || a_typeName == "unsigned int" || a_typeName == "uint32_t")
    return "VK_FORMAT_R32_UINT";
  else if(a_typeName == "ushort " || a_typeName == "unsigned short" || a_typeName == "uint16_t")
    return "VK_FORMAT_R16_UNORM"; // assume sample floats in [0,1]
  else if(a_typeName == "uchar " || a_typeName == "unsigned char" || a_typeName == "uint8_t")
    return "VK_FORMAT_R8_UNORM";  // assume sample floats in [0,1]
  else if(a_typeName == "int" || a_typeName == "int" || a_typeName == "int32_t")
    return "VK_FORMAT_R32_SINT";
  else if(a_typeName == "short"|| a_typeName == "int16_t")
    return "VK_FORMAT_R16_SNORM"; // assume sample floats in [-1,1]
  else if(a_typeName == "char " || a_typeName == "int8_t")
    return "VK_FORMAT_R8_SNORM";  // assume sample floats in [-1,1]

  else if(a_typeName == "uint2" || a_typeName == "uvec2")
    return "VK_FORMAT_R32G32_UINT";
  else if(a_typeName == "ushort2")
    return "VK_FORMAT_R16G16_UNORM";
  else if(a_typeName == "uchar2")
    return "VK_FORMAT_R8G8_UNORM";
  else if(a_typeName == "int2" || a_typeName == "ivec2")
    return "VK_FORMAT_R32G32_SINT";
  else if(a_typeName == "short2")
    return "VK_FORMAT_R16G16_SNORM";
  else if(a_typeName == "char2")
    return "VK_FORMAT_R8G8_SNORM";

  else if(a_typeName == "uint3" || a_typeName == "uvec3")
    return "VK_FORMAT_R32G32B32_UINT";
  else if(a_typeName == "ushort3")
    return "VK_FORMAT_R16G16B16_UNORM";
  else if(a_typeName == "uchar3")
    return "VK_FORMAT_R8G8B8_UNORM";
  else if(a_typeName == "int3" || a_typeName == "ivec3")
    return "VK_FORMAT_R32G32B32_SINT";
  else if(a_typeName == "short3")
    return "VK_FORMAT_R16G16B16_SNORM";
  else if(a_typeName == "char3")
    return "VK_FORMAT_R8G8B8_SNORM";

  else if(a_typeName == "uint4" || a_typeName == "uvec4")
    return "VK_FORMAT_R32G32B32A32_UINT";
  else if(a_typeName == "ushort4")
    return "VK_FORMAT_R16G16B16A16_UNORM";
  else if(a_typeName == "uchar4")
    return "VK_FORMAT_R8G8B8A8_UNORM";
  else if(a_typeName == "int4" || a_typeName == "ivec4")
    return "VK_FORMAT_R32G32B32A32_SINT";
  else if(a_typeName == "short4")
    return "VK_FORMAT_R16G16B16A16_SNORM";
  else if(a_typeName == "char4")
    return "VK_FORMAT_R8G8B8A8_SNORM";

  if(a_useHalFloat)
  {
    if(a_typeName == "float4" || a_typeName == "vec4" || a_typeName == "half4")
      return "VK_FORMAT_R16G16B16A16_SFLOAT";
    else if(a_typeName == "float3" || a_typeName == "vec3" || a_typeName == "half3")
      return "VK_FORMAT_R16G16B16_SFLOAT";
    else if(a_typeName == "float2" || a_typeName == "vec2" || a_typeName == "half2")
      return "VK_FORMAT_R16G16_SFLOAT";
    else if(a_typeName == "float" || a_typeName == "half")
      return "VK_FORMAT_R16_SFLOAT";
  }
  else
  {
    if(a_typeName == "float4" || a_typeName == "vec4")
      return "VK_FORMAT_R32G32B32A32_SFLOAT";
    else if(a_typeName == "float3" || a_typeName == "vec3")
      return "VK_FORMAT_R32G32B32_SFLOAT";
    else if(a_typeName == "float2" || a_typeName == "vec2")
      return "VK_FORMAT_R32G32_SFLOAT";
    else if(a_typeName == "float")
      return "VK_FORMAT_R32_SFLOAT";

    else if(a_typeName == "half4")
      return "VK_FORMAT_R16G16B16A16_SFLOAT";
    else if(a_typeName == "half3")
      return "VK_FORMAT_R16G16B16_SFLOAT";
    else if(a_typeName == "half2")
      return "VK_FORMAT_R16G16_SFLOAT";
    else if(a_typeName == "half")
      return "VK_FORMAT_R16_SFLOAT";
  }

  return "VK_FORMAT_R32G32B32A32_SFLOAT";
}


static bool IsZeroStartLoopStatement(const clang::Stmt* a_stmt, const clang::CompilerInstance& compiler)
{
  if(a_stmt == nullptr)
    return true;

  auto text = kslicer::GetRangeSourceCode(a_stmt->getSourceRange(), compiler);
  return (text == "0");
}

static bool HaveToBeOverriden(const kslicer::MainFuncInfo& a_func, const kslicer::MainClassInfo& a_classInfo)
{
  assert(a_func.Node != nullptr);
  if(!a_func.Node->isVirtual() && a_func.pattern != kslicer::PATTERN_TP::PATTERN_RTV)
  {
    for(const auto& var : a_func.InOuts)
    {
      if(var.sizeUserAttr.size() != 0)
      {
        std::cout << "  [kslicer]: [[size(\"...\")]] is specified for argument '" << var.name.c_str() << "', but Control Function " << a_func.Name.c_str() << " is not virtual" << std::endl;
        std::cout << "  [kslicer]: the Control Function which is supposed to be overriden must be virtual " << std::endl;
      }
    }

    return false;
  }

  for(const auto& var : a_func.InOuts)
  {
    if(var.kind == kslicer::DATA_KIND::KIND_POINTER)
    {
      if(var.sizeUserAttr.size() == 0) {
        std::cout << "  [kslicer]: warning, unknown data size for param " << var.name.c_str() << " of Control Function " << a_func.Name.c_str() << std::endl;
        std::cout << "  [kslicer]: the Control Function is declared virual, but kslicer can't generate implementation due to unknown data size of a pointer " << std::endl;
        std::cout << "  [kslicer]: use '[[size(\"...\")]]' after " << var.name.c_str() << std::endl;
        return false;
      }
    }
  }

  if(a_func.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
  {
    auto p = a_classInfo.allMemberFunctions.find(a_func.Name + "Block");
    if(p == a_classInfo.allMemberFunctions.end())
    {
      std::stringstream strOut;
      strOut << "virtual " << a_func.ReturnType << " " << a_func.Name << "Block(";
      for(uint32_t i=0; i < a_func.Node->getNumParams(); i++)
      {
        const clang::ParmVarDecl* pParam = a_func.Node->getParamDecl(i);
        const clang::QualType paramType = pParam->getType();
        strOut << paramType.getAsString() << " " << pParam->getNameAsString();
        if(i != a_func.Node->getNumParams()-1)
          strOut << ", ";
      }
      if(a_func.Node->getNumParams() != 0)
        strOut << ", ";
      strOut << "uint32_t a_numPasses = 1)";

      std::cout << "[kslicer]: warning, can't find virtual fuction '" << a_func.Name << "Block' in main class '" << a_classInfo.mainClassName.c_str() << "'" << std::endl;
      std::cout << "[kslicer]: When RTV pattern is used, for each Control Function 'XXX' you should define 'XXXBlock' virtual function with additional parameter for passes num. " << std::endl;
      std::cout << "[kslicer]: In your case it should be: '" << strOut.str() << "'" << std::endl;
      std::cout << "[kslicer]: This function will be overriden in the generated class. " << std::endl;
    }

    if(p != a_classInfo.allMemberFunctions.end())
    {
      if(!p->second->isVirtual())
        std::cout << "[kslicer]: warning, function '" << a_func.Name << "Block' should be virtual" << std::endl;
      //#TODO: check function prototype
    }
  }

  return true;
}

static std::string GetSizeExpression(const std::vector<std::string> a_sizeVars)
{
  if(a_sizeVars.size() == 0)
    return "0";

  if(a_sizeVars.size() == 1)
    return a_sizeVars[0];

  std::string exprText = a_sizeVars[0];
  for(size_t i=1;i<a_sizeVars.size();i++)
    exprText += ("*" + a_sizeVars[i]);
  return exprText;
}

static nlohmann::json GetJsonForFullCFImpl(const kslicer::MainFuncInfo& a_func, const kslicer::MainClassInfo& a_classInfo, const clang::CompilerInstance& compiler)
{
  nlohmann::json res;

  res["InputData"]  = std::vector<std::string>();
  res["OutputData"] = std::vector<std::string>();

  bool hasImages = false;

  for(const auto& var : a_func.InOuts)
  {
    if(!var.isTexture() && !var.isPointer())
      continue;
    nlohmann::json varData;
    varData["Name"]      = var.name;
    varData["IsTexture"] = var.isTexture();
    varData["IsTextureArray"] = (var.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY);

    std::string type = var.type;
    if(var.isPointer())
      type.erase(std::remove(type.begin(), type.end(), '*'), type.end());
    else if(var.isTexture())
    {
      varData["Format"] = kslicer::InferenceVulkanTextureFormatFromTypeName(a_classInfo.pShaderFuncRewriter->RewriteStdVectorTypeStr(var.containerDataType), false);
      hasImages = true;
    }

    varData["DataType"] = type; // TODO: if texture, get data type
    varData["DataSize"] = GetSizeExpression(var.sizeUserAttr);

    if(var.isConst)
      res["InputData"].push_back(varData);
    else
      res["OutputData"].push_back(varData);
  }

  // both SetVulkanInOutFor_ControlFunc(...) and ControlFuncCmd;
  //
  bool useBufferOffsets = false;
  std::stringstream callsOut;
  std::stringstream commandInOut;
  bool unclosedComma = false;

  for(uint32_t i=0; i < a_func.Node->getNumParams(); i++)
  {
    const clang::ParmVarDecl* pParam = a_func.Node->getParamDecl(i);
    const clang::QualType paramType = pParam->getType();
    callsOut << pParam->getNameAsString();
    if(i!=a_func.Node->getNumParams()-1)
      callsOut << ", ";

    if(paramType->isPointerType())       
    {
      if(useBufferOffsets)
        commandInOut << "tempBuffer, " << pParam->getNameAsString() << "Offset";
      else
        commandInOut << pParam->getNameAsString() << "GPU, 0";

      if(a_classInfo.pHostCC->IsWGPU())
         commandInOut << ", WGPU_WHOLE_SIZE"; // commandInOut << ", " << pParam->getNameAsString() << "Size";

      if(i!=a_func.Node->getNumParams()-1)
      {
        commandInOut << ", ";
        unclosedComma = true;
      }
      else
        unclosedComma = false;
    }
    else if(a_func.InOuts[i].isTexture())
    {
      commandInOut << pParam->getNameAsString() << "Img.image, " << pParam->getNameAsString() << "Img.view";
      if(i!=a_func.Node->getNumParams()-1)
      {
        commandInOut << ", ";
        unclosedComma = true;
      }
      else
        unclosedComma = false;
    }
  }


  if(unclosedComma)
    commandInOut << "0";
  res["ArgsOnCall"]     = callsOut.str();
  res["ArgsOnSetInOut"] = commandInOut.str();
  res["HasImages"]      = hasImages;

  return res;
}

static bool IgnoreArgForDS(size_t j, const std::vector<kslicer::ArgReferenceOnCall>& argsOnCall, const std::vector<kslicer::KernelInfo::ArgInfo>& args, const std::string& kernelName, bool isRTV)
{
  if(argsOnCall[j].name == "this") // if this pointer passed to kernel (used for virtual kernels), ignore it because it passe there anyway
    return true;
  bool ignoreArg = false;

  if(isRTV)
  {
    if(argsOnCall[j].argType == kslicer::KERN_CALL_ARG_TYPE::ARG_REFERENCE_CONST_OR_LITERAL)
      return true;

    if(argsOnCall[j].isExcludedRTV)
      return true;

    bool found     = false;
    size_t foundId = size_t(-1);
    for(size_t k=0;k<args.size();k++)
    {
      if(argsOnCall[j].name == args[k].name)
      {
        foundId = k;
        break;
      }
    }

    if(foundId != size_t(-1))
      ignoreArg = (args[foundId].isThreadID || args[foundId].isLoopSize || args[foundId].IsUser());
  }
  else if(j < args.size())
    ignoreArg = (args[j].isThreadID || args[j].isLoopSize || args[j].IsUser());

  return ignoreArg;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

/// the generated host code includes the header of the main class: types declared in source files or in headers included only from them are not visible there
static bool IsVisibleFromMainClassHeader(const clang::Decl* a_decl, const kslicer::MainClassInfo& a_classInfo, const clang::CompilerInstance& a_compiler)
{
  if(a_classInfo.mainClassASTNode == nullptr)
    return false;
  const clang::SourceManager& sm = a_compiler.getSourceManager();
  const clang::FileID mainFile   = sm.getFileID(sm.getExpansionLoc(a_classInfo.mainClassASTNode->getLocation()));
  clang::FileID file = sm.getFileID(sm.getExpansionLoc(a_decl->getLocation()));
  while(file.isValid())
  {
    if(file == mainFile)
      return true;
    const clang::SourceLocation includeLoc = sm.getIncludeLoc(file);
    if(includeLoc.isInvalid())
      return false;
    file = sm.getFileID(includeLoc);
  }
  return false;
}

nlohmann::json kslicer::PrepareJsonForAllCPP(const MainClassInfo& a_classInfo, const clang::CompilerInstance& compiler,
                                             const std::vector<MainFuncInfo>& a_methodsToGenerate,
                                             const std::vector<kslicer::DeclInClass>& usedDecl,
                                             const std::string& a_genIncude, const uint32_t    threadsOrder[3],
                                             const std::string& a_composImplName,
                                             const nlohmann::json& uboJson,
                                             const TextGenSettings& a_settings,
                                             const kslicer::IntersectionShader2& a_foundIS2)
{
  std::filesystem::path folderPath = a_classInfo.mainClassFileName.parent_path();
  std::string shaderPath           = "./" + a_classInfo.pShaderCC->ShaderFolder();
  std::filesystem::path mainInclude          = a_classInfo.mainClassFileInclude;
  std::filesystem::path mainIncludeGenerated = a_genIncude;

  MakeAbsolutePathRelativeTo(mainInclude, folderPath);
  MakeAbsolutePathRelativeTo(mainIncludeGenerated, folderPath);

  std::filesystem::path mainIncludeGeneratedAPI   = mainIncludeGenerated;
  mainIncludeGeneratedAPI.replace_extension("");
  mainIncludeGeneratedAPI.concat("_api.h");
  
  bool atLeastOneCFIsRTV = false; 

  //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  std::string prefixDataName = "";
  if(a_classInfo.composPrefix.size() != 0)
    prefixDataName = a_classInfo.composPrefix.begin()->second;

  json data;
  data["MainInclude"]        = mainInclude.u8string();
  data["MainIncludeApi"]     = mainIncludeGeneratedAPI.u8string();
  data["AdditionalIncludes"] = std::vector<std::string>();
  for(auto file : a_classInfo.cppIncudes)
    data["AdditionalIncludes"].push_back(file);
  data["UBO"]                = uboJson;
  data["MainClassName"]      = a_classInfo.mainClassName;
  data["MainClassSuffix"]    = a_classInfo.mainClassSuffix;
  data["MainClassSuffixLowerCase"] = ToLowerCase(a_classInfo.mainClassSuffix);
  data["MainClassMakerInterface"]  = a_settings.interfaceName;
  data["ShaderSingleFile"]   = a_classInfo.pShaderCC->ShaderSingleFile();
  data["ShaderGLSL"]         = a_classInfo.pShaderCC->IsGLSL();
  data["UseSeparateUBO"]     = a_classInfo.pShaderCC->UseSeparateUBOForArguments();
  data["UseSpecConstWgSize"] = a_classInfo.pShaderCC->UseSpecConstForWgSize();
  data["UsePersistentThreads"] = a_classInfo.persistentRTV;

  data["UseServiceMemCopy"]  = (a_classInfo.usedServiceCalls.find("memcpy") != a_classInfo.usedServiceCalls.end());
  data["UseServiceScan"]     = (a_classInfo.usedServiceCalls.find("exclusive_scan") != a_classInfo.usedServiceCalls.end()) || (a_classInfo.usedServiceCalls.find("inclusive_scan") != a_classInfo.usedServiceCalls.end());
  data["UseServiceSort"]     = (a_classInfo.usedServiceCalls.find("sort") != a_classInfo.usedServiceCalls.end());
  data["UseMatMult"]         = (a_classInfo.usedServiceCalls.find("MatMulTranspose") != a_classInfo.usedServiceCalls.end());
  data["GenGpuApi"]          = a_classInfo.genGPUAPI;
  data["UseRayGen"]          = a_settings.enableRayGen;
  data["ForceRayGen"]        = a_settings.enableRayGenForce;
  data["UseMotionBlur"]      = a_settings.enableMotionBlur;
  data["UseCallable"]        = a_settings.enableCallable;
  data["EnableTimeStamps"]   = a_settings.enableTimeStamps;
  data["UsePipelineCache"]   = a_settings.usePipelineCache;
  data["GPDynamicRendering"] = a_settings.gpDynamicRendering && a_classInfo.graphics.Used(); // Vulkan 1.3 is required only if there are draws
  data["GPOptimalLayouts"]   = a_settings.gpOptimalLayouts   && a_classInfo.graphics.Used(); // see AddGraphicsToHostJson
  if(a_settings.enableTimeStamps)
  {
    // The pool must cover the timestamps of EVERY control function: in megakernel mode RTV functions
    // use kernel slot 0 (TS_START = 0, TS_SIZE = 1), while non-RTV (IPV) functions of the same class
    // still record one slot per kernel call in [startTSNumber, endTSNumber).
    size_t tsSize = a_classInfo.megakernelRTV ? a_classInfo.megakernelsByName.size() : size_t(a_classInfo.m_timestampPoolSize);
    for(const auto& mainFunc : a_methodsToGenerate)
    {
      const size_t endTS = mainFunc.megakernel.isMega ? size_t(1) : mainFunc.endTSNumber;
      tsSize = std::max(tsSize, endTS);
    }
    data["TimeStampSize"]    = tsSize;
  }
  else if(a_classInfo.megakernelRTV)
    data["TimeStampSize"]    = a_classInfo.megakernelsByName.size();
  else
    data["TimeStampSize"]    = a_classInfo.m_timestampPoolSize;
  
  data["UseCUB"]      = a_settings.useCUBforCUDA;
  data["SkipReadUBO"] = a_settings.skipUBORead;
  data["WGPU_VER"]    = a_settings.wgpu_ver;
  data["VecUBO"] = a_classInfo.placeVectorsInUBO;
  data["cuda"]   = a_classInfo.pHostCC->Name();
  data["ForceProxy"] = a_settings.forceRTXProxy;
  data["UseVulkan11"]= (a_settings.vulkan_ver == 11);

  const bool hasBufferReferenceBind = a_classInfo.HasBufferReferenceBind();
  
  uint32_t totalCallableShaders = 0;
  data["Hierarchies"]           = kslicer::PutHierarchiesDataToJson(a_classInfo.m_vhierarchy, compiler, a_classInfo);
  data["CallableStructures"]    = kslicer::ListCallableStructures  (a_classInfo.m_vhierarchy, compiler, a_classInfo, totalCallableShaders);
  data["CallablesTotal"]        = totalCallableShaders;
  data["IntersectionHierarhcy"] = kslicer::FindIntersectionHierarchy(data["Hierarchies"]);
  data["HasAllRefs"]            = bool(a_classInfo.m_allRefsFromVFH.size() != 0) || hasBufferReferenceBind; //

  bool hasTextureArray = false;
  bool hasIntersectionShaders = false;

  if(a_classInfo.m_allRefsFromVFH.size() != 0 || hasBufferReferenceBind)
  {
    data["AllReferences"] = std::vector<json>();
    for(auto ref : a_classInfo.m_allRefsFromVFH) {
      json refJson;
      refJson["Name"] = ref.name;
      refJson["Type"] = kslicer::CleanTypeName(ref.typeOfElem);
      data["AllReferences"].push_back(refJson);
    }
  }

  data["RemapTables"] = std::vector<json>();
  for(const auto& vfh : a_classInfo.m_vhierarchy)
  {
    if(!vfh.second.hasIntersection)
      continue;

    json local;
    local["Name"]          = vfh.second.interfaceName;
    local["BType"]         = "RemapTable";
    local["DType"]         = "uvec2";
    local["InterfaceName"] = vfh.second.interfaceName;
    local["AccelName"]     = vfh.second.accStructName;
    data["RemapTables"].push_back(local);
  }

  if(data["UseServiceScan"])
  {
    data["ServiceScan"] = std::vector<std::string>();
    for(auto sortImpl : a_classInfo.serviceCalls) {
      if (sortImpl.second.opName == "scan") {
        json local;
        local["Type"]   = kslicer::CleanTypeName(sortImpl.second.dataTypeName);
        local["Lambda"] = "+";
        data["ServiceScan"].push_back(local);
      }
    }
  }

  if(data["UseServiceSort"])
  {
    data["ServiceSort"] = std::vector<std::string>();
    for(auto sortImpl : a_classInfo.serviceCalls) {
      if (sortImpl.second.opName == "sort") {
        json local;
        local["Type"]   = kslicer::CleanTypeName(sortImpl.second.dataTypeName);
        local["Lambda"] = sortImpl.second.lambdaSource;
        data["ServiceSort"].push_back(local);
      }
    }
  }

  data["HasPrefixData"]      = (a_classInfo.composPrefix.size() != 0);
  data["PrefixDataName"]     = prefixDataName;
  data["PrefixDataClass"]    = a_composImplName;
  data["PrefixDataInclude"]  = ""; // header of the implementation if the main class header does not include it (CUDA host code uses its data)
  if(a_classInfo.composImplASTNode != nullptr && !IsVisibleFromMainClassHeader(a_classInfo.composImplASTNode, a_classInfo, compiler))
  {
    const clang::SourceManager& sm = compiler.getSourceManager();
    const auto* pFile = sm.getFileEntryForID(sm.getFileID(sm.getExpansionLoc(a_classInfo.composImplASTNode->getLocation())));
    if(pFile != nullptr)
      data["PrefixDataInclude"] = std::filesystem::path(pFile->getName().str()).filename().u8string(); // its folder is in include paths of CrossRT
  }
  data["ShaderFolderPrefix"] = a_classInfo.shaderFolderPrefix;

  ///////////////////////////////////////////////////////////////////////////
  data["SpecConstants"] = std::vector<std::string>();
  {
    auto excludedNames = a_classInfo.GetExcludedNames();
    std::map<std::string, kslicer::DeclInClass> specConsts;
    for(const auto decl : usedDecl)
    {
      if(!decl.extracted)
        continue;
      if(excludedNames.find(decl.type) != excludedNames.end())
        continue;
      if(a_classInfo.pShaderCC->IsGLSL() && decl.name.find("KSPEC_") != std::string::npos) { // process specialization constants, remove them from normal constants
        std::string val = kslicer::GetRangeSourceCode(decl.srcRange, compiler);
        specConsts[val] = decl;
        continue;
      }
    }
    for(auto keyval : specConsts)
    {
      json kspec;
      kspec["Name"] = keyval.second.name;
      kspec["Id"]   = keyval.first;
      data["SpecConstants"].push_back(kspec);
    }
    if(specConsts.size() != 0)
    {
      auto pListReqFeatures = a_classInfo.allMemberFunctions.find("ListRequiredFeatures");
      if(pListReqFeatures == a_classInfo.allMemberFunctions.end()) {
        std::cout << "  [kslicer]: warning, KSPEC_** opt. is used, but can't find fuction 'ListRequiredFeatures': " << std::endl;
        std::cout << "  [kslicer]: you should define it: 'virtual std::vector<uint32_t> ListRequiredFeatures();'" << std::endl;
      }
    }
  }
  ///////////////////////////////////////////////////////////////////////////

  data["PlainMembersUpdateFunctions"]  = "";
  data["VectorMembersUpdateFunctions"] = "";
  data["KernelsDecls"]                 = std::vector<std::string>();
  if(a_classInfo.megakernelRTV)
  {
    for(const auto& cf: a_classInfo.mainFunc)
      if(cf.pattern == PATTERN_TP::PATTERN_RTV)
        data["KernelsDecls"].push_back("virtual void " + cf.megakernel.DeclCmd + ";");

    for(const auto& k : a_classInfo.kernels)
      if(k.second.pattern != PATTERN_TP::PATTERN_RTV && k.second.gpStage == kslicer::GP_STAGE::NONE)
        data["KernelsDecls"].push_back("virtual void " + k.second.DeclCmd + ";");
  }
  else
  {
    for(const auto& k : a_classInfo.kernels)
      if(k.second.gpStage == kslicer::GP_STAGE::NONE) // vertex and pixel shaders are executed by draws, see graphics_pipeline.cpp
        data["KernelsDecls"].push_back("virtual void " + k.second.DeclCmd + ";");
  }

  data["TotalDSNumber"]   = a_classInfo.allDescriptorSetsInfo.size();
  data["VectorMembers"]   = std::vector<json>();
  data["TextureMembers"]  = std::vector<json>();
  data["TexArrayMembers"] = std::vector<json>();
  data["SceneMembers"]    = std::vector<json>(); // ray tracing specific objects
  for(size_t memberId = 0; memberId < a_classInfo.dataMembers.size(); memberId++)
  {
    const auto var = a_classInfo.dataMembers[memberId];
    if(var.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED || var.IsUsedTexture())
      data["TextureMembers"].push_back(var.name);
    else if(var.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY) {
      data["TexArrayMembers"].push_back(var.name);
      hasTextureArray = true;
    }
    else if(var.isContainer && (kslicer::IsVectorContainer(var.containerType) || kslicer::IsHashMapContainer(var.containerType)))
    {
      std::string cleanName = var.name;
      ReplaceFirst(cleanName, prefixDataName + "_", "");
      json local;
      local["Name"]      = var.name;
      local["IsHashMap"] = kslicer::IsHashMapContainer(var.containerType);
      local["KeyType"]   = "";
      auto pHashMap = a_classInfo.hashMaps.find(var.name);
      if(pHashMap != a_classInfo.hashMaps.end())
        local["KeyType"] = (pHashMap->second.keyType == "int") ? "int32_t" : "uint32_t";
      local["CleanName"] = cleanName;
      local["Type"]      = var.type;
      local["DataType"]  = kslicer::CleanTypeName(var.containerDataType);
      local["HasPrefix"] = var.hasPrefix;
      ////////////////////////////////////////////////////////////////////
      MainClassInfo::VFH_LEVEL level = MainClassInfo::VFH_LEVEL_1;
      bool isVFHBuffer        = a_classInfo.IsVFHBuffer(var.name, &level);
      local["IsVFHBuffer"]    = isVFHBuffer;
      local["VFHLevel"]       = int(level);
      ////////////////////////////////////////////////////////////////////
      data["VectorMembers"].push_back(local);
    }
    else if(var.isContainer && kslicer::IsPointerContainer(var.containerType) &&
                               ((var.containerDataType == "struct ISceneObject") ||
                                (var.containerDataType == "class ISceneObject"))) 
    {
      // when composed class is not completely replace ISceneObject but work together with an implementation
      //
      std::string cleanDataType = kslicer::CleanTypeName(var.containerDataType);
      if(a_classInfo.composPrefix.find(cleanDataType) == a_classInfo.composPrefix.end() || var.hasIntersectionShader) 
      {
        json local;
        local["Name"]                  = var.name;
        local["HasIntersectionShader"] = var.hasIntersectionShader; //
        local["IntersectionImplName"]  = var.intersectionClassName; //
        local["HasIntersectionShader2"]= (a_foundIS2.shaderName != "");
        data["SceneMembers"].push_back(local);
      }
    }
  }

  data["SamplerMembers"] = std::vector<std::string>();
  for(const auto& member : a_classInfo.allDataMembers)
  {
    if(kslicer::IsSamplerTypeName(member.second.type))
      data["SamplerMembers"].push_back(member.second.name);
  }

  data["Constructors"] = std::vector<std::string>();
  for(auto ctor : a_classInfo.ctors)
  {
    std::string fNameGented = "";
    std::string fNameOrigin = "";

    for(unsigned i=0;i<ctor->getNumParams();i++)
    {
      auto pParam = ctor->getParamDecl(i);
      auto qt     = pParam->getType();

      clang::PrintingPolicy policy(ctor->getASTContext().getLangOpts());
      policy.Bool = 1;
      std::string paramType = clang::TypeName::getFullyQualifiedName(qt, ctor->getASTContext(), policy); // types nested in the class are used outside of it in 'Create...()'
      if(paramType == "_Bool")
        paramType = "bool";
      fNameGented += paramType + " " + pParam->getNameAsString();
      fNameOrigin += pParam->getNameAsString();

      if(i < ctor->getNumParams()-1)
      {
        fNameOrigin += ", ";
        fNameGented += ", ";
      }
    }

    json local;
    local["ClassName"] = ctor->getNameInfo().getName().getAsString();
    local["NumParams"] = ctor->getNumParams();
    local["Params"]    = fNameGented;
    local["PrevCall"]  = fNameOrigin;
    data["Constructors"].push_back(local);
  }

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  data["IncludeClassDecl"]    = mainIncludeGenerated.u8string();
  data["TotalDescriptorSets"] = a_classInfo.allDescriptorSetsInfo.size(); // #TODO: REFACTOR THIS !!!
  data["TotalDSNumber"]       = a_classInfo.allDescriptorSetsInfo.size(); // #TODO: REFACTOR THIS !!!

  size_t allClassVarsSizeInBytes = 0;
  for(const auto& var : a_classInfo.dataMembers)
    allClassVarsSizeInBytes += var.sizeInBytes;

  data["AllClassVarsSize"]  = allClassVarsSizeInBytes;

  kslicer::umap<std::string, DataMemberInfo> containersInfo;
  containersInfo.reserve(a_classInfo.dataMembers.size());

  data["ClassVars"] = std::vector<std::string>();
  for(const auto& v : a_classInfo.dataMembers)
  {
    if(v.isContainerInfo)
    {
      containersInfo[v.name] = v;
      continue;
    }

    if(v.isContainer || v.usage == kslicer::DATA_USAGE::USAGE_KERNEL_LOCAL) // kernel local variables in UBO are not class members
      continue;

    json local;
    local["Name"]       = v.name;
    local["Offset"]     = v.offsetInTargetBuffer;
    local["Size"]       = v.sizeInBytes;
    local["IsArray"]    = v.isArray;
    local["ArraySize"]  = v.arraySize;
    local["IsConst"]    = v.isConst;
    local["Type"]       = kslicer::CleanTypeName(v.type);
    local["HasPrefix"]  = v.hasPrefix;
    local["PrefixName"] = v.prefixName;
    if(v.hasPrefix)
    {
      std::string cleanName = v.name;
      ReplaceFirst(cleanName, v.prefixName + "_", "");
      local["CleanName"] = cleanName;
    }
    else
      local["CleanName"] = v.name;
    data["ClassVars"].push_back(local);
  }

  // 'CommitAppendedData()': plain member vectors are tracked (size, capacity) and split to groups ("appendGroups" in config),
  // each group has a separate memory allocation and is re-allocated as a whole; vectors not listed in config form 'otherGroup'
  //
  const bool hasCommitAppended = (a_classInfo.allMemberFunctions.find("CommitAppendedData") != a_classInfo.allMemberFunctions.end());
  kslicer::umap<std::string, int> appendGroupOfVector; // tracked vector name ==> group id
  kslicer::umap<std::string, int> appendGroupInConfig; // vector name from config ==> group id
  std::vector<std::string>             appendGroupNames;
  for(const auto& group : a_classInfo.appendGroups)
  {
    for(const auto& vecName : group.second)
      appendGroupInConfig[vecName] = int(appendGroupNames.size());
    appendGroupNames.push_back(group.first);
  }
  const int appendOtherGroupId = int(appendGroupNames.size());
  appendGroupNames.push_back("otherGroup");
  data["AppendVectors"] = std::vector<json>();
  data["AppendGroups"]  = std::vector<json>();

  data["ClassVectorVars"]   = std::vector<json>();
  data["NNWeights"]         = std::vector<json>();
  for(const auto& nn : a_classInfo.nnLayersOfWeights)
  {
    json local;
    local["Weights"] = nn.first;
    local["Layers"]  = nn.second;
    data["NNWeights"].push_back(local);
  }
  data["HasHashMaps"]       = false;
  data["ClassTextureVars"]  = std::vector<json>();
  data["ClassTexArrayVars"] = std::vector<json>();
  for(const auto& v : a_classInfo.dataMembers)
  {
    if(!v.isContainer || v.usage != kslicer::DATA_USAGE::USAGE_USER)
      continue;

    if(v.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED)
    {
      json local;
      local["Name"]        = v.name;
      local["Usage"]       = "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT";
      local["NeedUpdate"]  = true;
      local["Format"]      = v.name + "->format()";
      local["AccessSymb"]  = "->";
      local["NeedSampler"] = true;
      local["HasPrefix"]   = v.hasPrefix;
      local["PrefixName"]  = v.prefixName;
      local["WithBuffRef"] = false;
      data["ClassTextureVars"].push_back(local);
    }
    else if(v.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
    {
      json local;
      local["Name"] = v.name;
      local["Usage"]       = "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT";
      local["NeedUpdate"]  = true;
      local["Format"]      = v.name + "->format()";
      local["AccessSymb"]  = "->";
      local["NeedSampler"] = true;
      local["HasPrefix"]   = v.hasPrefix;
      local["PrefixName"]  = v.prefixName;
      local["WithBuffRef"] = false;
      data["ClassTexArrayVars"].push_back(local);
      hasTextureArray = true;
    }
    else if(v.IsUsedTexture())
    {
      json local;
      local["Name"]       = v.name;
      local["Format"]     = kslicer::TextureMemberVulkanFormat(v, a_classInfo.pShaderFuncRewriter->RewriteStdVectorTypeStr(v.containerDataType), a_classInfo.halfFloatTextures);
      local["Usage"]      = "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT";
      local["NeedUpdate"] = false;
      local["NeedSampler"] = false;
      local["AccessSymb"] = ".";

      if(v.tmask == TEX_ACCESS::TEX_ACCESS_SAMPLE ||
         v.tmask == TEX_ACCESS::TEX_ACCESS_READ   ||
         v.tmask == TEX_ACCESS::TEX_ACCESS_NOTHING) // TEX_ACCESS_NOTHING arises due to passing textures to functions
      {
        local["Usage"]      = "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT";
        local["NeedUpdate"] = true;
      }
      else if( int(v.tmask) == (int(TEX_ACCESS::TEX_ACCESS_READ) | int(TEX_ACCESS::TEX_ACCESS_SAMPLE)))
      {
        local["Usage"]      = "VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT";
        local["NeedUpdate"] = true;
      }
      else if( int(v.tmask) == (int(TEX_ACCESS::TEX_ACCESS_READ)   | int(TEX_ACCESS::TEX_ACCESS_WRITE)) )
      {
        local["Usage"]      = "VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT"; // Slang reads images, which are not written by kernel, as sampled images
        local["NeedUpdate"] = false;
      }
      else if( int(v.tmask) == (int(TEX_ACCESS::TEX_ACCESS_SAMPLE) | int(TEX_ACCESS::TEX_ACCESS_WRITE)))
      {
        local["Usage"]      = "VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT";
        local["NeedUpdate"] = false;
      }

      local["HasPrefix"]      = v.hasPrefix;
      local["PrefixName"]     = v.prefixName;
      if(v.hasPrefix)
         local["AccessSymb"]     = "->";
      local["WithBuffRef"] = false;
      data["ClassTextureVars"].push_back(local);
    }
    else if(v.isContainer && (kslicer::IsVectorContainer(v.containerType) || kslicer::IsHashMapContainer(v.containerType)))
    {
      std::string sizeName     = v.name + "_size";
      std::string capacityName = v.name + "_capacity";

      auto p1 = containersInfo.find(sizeName);
      auto p2 = containersInfo.find(capacityName);

      assert(p1 != containersInfo.end() && p2 != containersInfo.end());
      
      kslicer::MainClassInfo::VFHHierarchy hierarchy;
      MainClassInfo::VFH_LEVEL level = MainClassInfo::VFH_LEVEL_1;
      bool isVFHBuffer = a_classInfo.IsVFHBuffer(v.name, &level, &hierarchy);

      json local;
      local["Name"]           = v.name;
      local["SizeOffset"]     = p1->second.offsetInTargetBuffer;
      local["CapacityOffset"] = p2->second.offsetInTargetBuffer;
      local["TypeOfData"]     = kslicer::CleanTypeName(v.containerDataType);
      local["AccessSymb"]     = ".";
      local["NeedSampler"]    = false;
      local["HasPrefix"]      = v.hasPrefix;
      local["PrefixName"]     = v.prefixName;
      local["IsVFHBuffer"]    = isVFHBuffer;
      local["VFHLevel"]       = int(level);
      
      if(isVFHBuffer && int(level) >= 2 ) 
      {
        json found;
        for(auto h : data["Hierarchies"])
          if(h["Name"] == hierarchy.interfaceName)
            found = h;
        local["Hierarchy"] = found;
      }
      else
        local["Hierarchy"] = json();

      if(v.hasPrefix)
         local["AccessSymb"] = "->";

      local["WithBuffRef"] = false;
      auto pFound = a_classInfo.allDataMembers.find(v.name);
      if(pFound != a_classInfo.allDataMembers.end())
        local["WithBuffRef"] = pFound->second.bindWithRef;

      local["IsHashMap"] = false;
      auto pHashMap = a_classInfo.hashMaps.find(v.name);
      if(pHashMap != a_classInfo.hashMaps.end()) // std::unordered_map<Key,X> ==> buffer of slots {X val; Key key;}
      {
        const auto& map = pHashMap->second;
        local["IsHashMap"]   = true;
        local["WithBuffRef"] = false;
        local["TypeOfData"]  = map.slotType;
        local["SlotType"]    = map.slotType;
        local["SlotSize"]    = map.slotSize;
        local["PadWords"]    = map.padWords;
        local["KeyType"]     = (map.keyType == "int") ? "int32_t" : "uint32_t";
        local["ValueType"]   = map.valueType;
        local["Sentinel"]    = (map.keyType == "int") ? "INT32_MIN" : "UINT32_MAX";
        data["HasHashMaps"]  = true;
      }
      else if(kslicer::IsHashMapContainer(v.containerType))
        continue;

      // LiteNN: weights bound to table of layers are repacked for cooperative vectors, the table is uploaded with GPU offsets
      local["IsNNWeights"] = (a_classInfo.nnLayersOfWeights.find(v.name) != a_classInfo.nnLayersOfWeights.end());
      local["IsNNLayers"]  = false;
      for(const auto& nn : a_classInfo.nnLayersOfWeights)
        if(nn.second == v.name)
          local["IsNNLayers"] = true;
      if(local["IsNNLayers"].get<bool>())
        local["TypeOfData"] = "LiteNN::Layer";

      local["AppendId"]      = -1;
      local["AppendGroup"]   = -1;
      local["AppendRewrite"] = false;
      if(hasCommitAppended)
      {
        const bool plainVector = !local["IsHashMap"].get<bool>() && !isVFHBuffer && !local["WithBuffRef"].get<bool>() &&
                                 !local["IsNNWeights"].get<bool>() && !local["IsNNLayers"].get<bool>();
        if(plainVector)
        {
          auto pGroup        = appendGroupInConfig.find(v.name);
          const int groupId  = (pGroup == appendGroupInConfig.end()) ? appendOtherGroupId : pGroup->second;
          local["AppendId"]      = int(data["AppendVectors"].size());
          local["AppendGroup"]   = groupId;
          local["AppendRewrite"] = (a_classInfo.appendRewriteGroups.count(appendGroupNames[groupId]) != 0);
          local["AppendGroupName"] = appendGroupNames[groupId];
          appendGroupOfVector[v.name] = groupId;
          data["AppendVectors"].push_back(local);
        }
        else
          std::cout << "  [kslicer]: warning, 'CommitAppendedData' does not track '" << v.name.c_str() << "' (hash map, virtual objects or buffer reference), call 'CommitDeviceData' after changing it" << std::endl;
      }

      data["ClassVectorVars"].push_back(local);
    }
    // TODO: add processing for Scene/Acceleration structures

  }

  if(hasCommitAppended)
  {
    for(int groupId = 0; groupId < int(appendGroupNames.size()); groupId++)
    {
      json group;
      group["Id"]      = groupId;
      group["Name"]    = appendGroupNames[groupId];
      group["Vectors"] = std::vector<json>();
      group["Rewrite"] = (a_classInfo.appendRewriteGroups.count(appendGroupNames[groupId]) != 0);
      for(const auto& vec : data["AppendVectors"])
        if(vec["AppendGroup"].get<int>() == groupId)
          group["Vectors"].push_back(vec);
      data["AppendGroups"].push_back(group);
    }
    for(const auto& groupName : a_classInfo.appendRewriteGroups)
      if(std::find(appendGroupNames.begin(), appendGroupNames.end(), groupName) == appendGroupNames.end())
        std::cout << "  [kslicer]: warning, 'appendRewriteGroups' contains unknown group '" << groupName.c_str() << "'" << std::endl;
    for(const auto& vecGroup : appendGroupInConfig)
      if(appendGroupOfVector.find(vecGroup.first) == appendGroupOfVector.end())
        std::cout << "  [kslicer]: warning, 'appendGroups/" << appendGroupNames[vecGroup.second].c_str() << "' contains '" << vecGroup.first.c_str() << "', which is not a member vector used on GPU" << std::endl;
  }
  else if(!a_classInfo.appendGroups.empty())
    std::cout << "  [kslicer]: warning, 'appendGroups' is set in config, but function 'CommitAppendedData' is not found in class" << std::endl;
  data["HasCommitAppendedFunc"] = hasCommitAppended;

  data["RedVectorVars"] = std::vector<std::string>();
  for(const auto& v : a_classInfo.dataMembers)
  {
    if(!v.isContainer || v.usage != kslicer::DATA_USAGE::USAGE_SLICER_REDUCTION)
      continue;

    json local;
    local["Name"] = v.name;
    local["Type"] = kslicer::CleanTypeName(v.containerDataType);

    data["RedVectorVars"].push_back(local);
  }

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  std::vector<kslicer::KernelInfo> currKernels;
  if(a_classInfo.megakernelRTV)
  {
    for(auto& cf : a_classInfo.mainFunc)
      if(cf.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
        currKernels.push_back(cf.megakernel);

    for(const auto& nk : a_classInfo.kernels)
      if(nk.second.pattern != kslicer::PATTERN_TP::PATTERN_RTV)
        currKernels.push_back(nk.second);
  }
  else
  {
    for(const auto& nk : a_classInfo.kernels)
      currKernels.push_back(nk.second);
  }

  std::vector<std::string> kernelsCallCmdDecl;
  if(kernelsCallCmdDecl.size() == 0)
  {
    kernelsCallCmdDecl.reserve(a_classInfo.kernels.size());
    for(const auto& k : currKernels)
      kernelsCallCmdDecl.push_back(k.DeclCmd);
  }

  auto kernelDeclByName = MakeMapForKernelsDeclByName(kernelsCallCmdDecl);

  data["MultipleSourceShaders"] = !a_classInfo.pShaderCC->IsSingleShader();
  data["ShaderFolder"]          = a_classInfo.pShaderCC->ShaderFolder();
  data["ContantUBO"]            = a_settings.uboIsAlwaysConst;
  data["UniformUBO"]            = a_settings.uboIsAlwaysUniform; 

  data["IndirectBufferSize"] = a_classInfo.m_indirectBufferSize;
  data["IndirectDispatches"] = std::vector<json>();
  data["Kernels"]            = std::vector<json>();
  data["ISV2"]               = std::vector<json>();

  kslicer::uset<std::string> ISAccels;

  bool useSubgroups = false;
  int subgroupMaxSize = 0;

  for(const auto& k : currKernels)
  {
    std::string kernName = a_classInfo.RemoveKernelPrefix(k.name);
    const auto auxArgs   = GetUserKernelArgs(k.args);

    std::string outFileName = k.name + "_UpdateIndirect" + ".cl.spv";
    std::string outFilePath = shaderPath + "/" + outFileName;

    useSubgroups    = useSubgroups || k.enableSubGroups;
    subgroupMaxSize = std::max(subgroupMaxSize, int(k.warpSize));

    if(k.isIndirect)
    {
      json indirectJson;
      indirectJson["KernelName"]   = kernName;
      indirectJson["OriginalName"] = k.name;
      indirectJson["ShaderPath"]   = outFilePath.c_str();
      indirectJson["Offset"]       = k.indirectBlockOffset;
      data["IndirectDispatches"].push_back(indirectJson);
    }

    hasIntersectionShaders = hasIntersectionShaders || k.hasIntersectionShader2;
    if(k.hasIntersectionShader2)
    {
      auto pFound = ISAccels.find(k.intersectionShader2Info.accObjName);
      if(pFound == ISAccels.end())
      {
        json isJson;
        isJson["IS2_AccObjName"] = k.intersectionShader2Info.accObjName;
        isJson["IS2_BufferName"] = k.intersectionShader2Info.bufferName;
        isJson["IS2_ShaderName"] = k.intersectionShader2Info.shaderName;
        isJson["IS2_TriTagName"] = k.intersectionShader2Info.triTagName;
        data["ISV2"].push_back(isJson);
        ISAccels.insert(k.intersectionShader2Info.accObjName);
      }
    }

    json kernelJson;
    kernelJson["Name"]           = kernName;
    kernelJson["OriginalName"]   = k.name;
    kernelJson["IsIndirect"]     = k.isIndirect;
    kernelJson["PartIndex"]      = k.partIndex;                                // kernel with several top level loops:
    kernelJson["PartOf"]         = (k.partIndex > 0) ? k.funcName : std::string(""); // part #N > 0 is launched after part #0
    kernelJson["IndirectOffset"] = k.indirectBlockOffset;
    kernelJson["IsMega"]         = k.isMega;
    kernelJson["ArgCount"]       = k.args.size();
    kernelJson["HasLoopInit"]    = k.hasInitPass;
    kernelJson["HasLoopFinish"]  = k.hasFinishPassSelf;
    kernelJson["Decl"]           = kernelDeclByName[kernName];
    kernelJson["IsRTV"]          = (k.pattern == PATTERN_TP::PATTERN_RTV);
    kernelJson["IsGraphics"]     = (k.gpStage != kslicer::GP_STAGE::NONE);
    kernelJson["GPStageFlags"]   = (k.gpStage == kslicer::GP_STAGE::VERTEX) ? "VK_SHADER_STAGE_VERTEX_BIT" : "VK_SHADER_STAGE_FRAGMENT_BIT";

    std::string originalSourceCode = kslicer::GetRangeSourceCode(k.astNode->getSourceRange(), compiler);
    ReplaceFirst(originalSourceCode, "\n", "");
    const auto begPos = originalSourceCode.find("::") + 2;
    const auto endPos = originalSourceCode.find(")") + 1;
    kernelJson["OriginalDecl"] = originalSourceCode.substr(begPos, endPos - begPos);
    if(a_classInfo.pHostCC->IsCUDA()) // 'name(params)' from AST: also for kernels defined in the class
    {
      std::string decl = k.astNode->getNameAsString() + "(";
      for(unsigned i = 0; i < k.astNode->getNumParams(); i++)
        decl += kslicer::GetRangeSourceCode(k.astNode->getParamDecl(i)->getSourceRange(), compiler) + (i + 1 < k.astNode->getNumParams() ? ", " : "");
      kernelJson["OriginalDecl"] = decl + ")";
    }
    
    kernelJson["Args"]           = std::vector<json>();
    kernelJson["threadDim"]      = a_classInfo.GetKernelTIDArgs(k).size();
    kernelJson["UseRayGen"]      = k.enableRTPipeline && a_settings.enableRayGen;       // duplicate these options for kernels so we can
    kernelJson["UseMotionBlur"]  = k.enableRTPipeline && a_settings.enableMotionBlur;   // generate some kernels in comute and some in ray tracing mode
    kernelJson["EnableBlockExpansion"] = k.be.enabled;
    
    uint32_t totalCallableShaders = 0;
    auto selectedVFH                    = a_classInfo.SelectVFHOnlyUsedByKernel(a_classInfo.m_vhierarchy, k);
    kernelJson["Hierarchies"]           = kslicer::PutHierarchiesDataToJson(selectedVFH, compiler, a_classInfo);
    kernelJson["IntersectionHierarhcy"] = kslicer::FindIntersectionHierarchy(kernelJson["Hierarchies"]);
    kernelJson["CallableStructures"]    = kslicer::ListCallableStructures(selectedVFH, compiler, a_classInfo, totalCallableShaders);
    kernelJson["CallablesTotal"]        = totalCallableShaders;

    bool hasIntersectionShader = false;
    if(k.enableRTPipeline) 
    {
      for(auto h : kernelJson["Hierarchies"]) 
        for(auto impl : h["Implementations"]) 
          for(auto f : impl["MemberFunctions"])
            if(f["IsIntersection"])
              hasIntersectionShader = true;
      kernelJson["HasIntersection"] = true;
    }
    else
      kernelJson["HasIntersection"] = false;

    size_t actualSize = 0;
    for(const auto& arg : k.args)
    {
      const auto pos1 = arg.type.find(std::string("class ")  + a_classInfo.mainClassName);
      const auto pos2 = arg.type.find(std::string("struct ") + a_classInfo.mainClassName);
      const auto pos3 = arg.type.find(a_classInfo.mainClassName);
      if(arg.isThreadID || arg.isLoopSize || arg.IsUser() ||                                  // exclude TID and loopSize args bindings
         pos1 != std::string::npos || pos2 != std::string::npos || pos3 != std::string::npos) // exclude special case of passing MainClass to virtual kernels
        continue;

      json argData;
      argData["Name"]  = arg.name;
      argData["Flags"] = kernelJson["StageFlags"]; // "VK_SHADER_STAGE_COMPUTE_BIT";
      argData["Count"] = "1";
      argData["Id"]    = actualSize;
      argData["IsTextureArray"] = false;
      argData["WithBuffRef"]    = false;

      if(arg.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
      {
        argData["Count"] = arg.name + ".size()";
        argData["Type"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
        argData["IsTextureArray"] = true;
        hasTextureArray = true;
      }
      else if(arg.IsTexture() && TexturesByKind(a_classInfo))
      {
        argData["Type"] = kslicer::TextureDescriptorType(kslicer::ShaderTextureKind(k, k.texAccessInArgs, arg.name));
      }
      else if(arg.IsTexture())
      {
        auto pAccessFlags = k.texAccessInArgs.find(arg.name);
        if(pAccessFlags->second == TEX_ACCESS::TEX_ACCESS_SAMPLE)
        {
          argData["Type"] = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
        }
        else
        {
          argData["Type"] = "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
        }
      }
      else if(arg.isContainer && arg.containerDataType == "struct ISceneObject")
      {
        argData["Type"] = "VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR";
      }
      else
      {
        argData["Type"] = "VK_DESCRIPTOR_TYPE_STORAGE_BUFFER";
      }

      kernelJson["Args"].push_back(argData);
      actualSize++;
    }

    for(const auto& container : k.usedContainers) // TODO: add support fo textures (!!!)
    {
      if(container.second.bindWithRef) // do not pass it to shader via descriptor set because we pass it with separate buffer reference
        continue;

      json argData;
      argData["Name"]  = container.second.name;
      argData["Flags"] = "VK_SHADER_STAGE_COMPUTE_BIT";
      argData["Id"]    = actualSize;
      argData["Count"] = "1";
      argData["IsTextureArray"] = false;
      argData["WithBuffRef"]    = container.second.bindWithRef;

      if(container.second.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
      {
        argData["Type"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
        argData["Count"] = container.second.name + ".size()";
        argData["IsTextureArray"] = true;
        hasTextureArray = true;
      }
      else if(container.second.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED)
      {
        argData["Type"] = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
      }
      else if(container.second.isTexture() && TexturesByKind(a_classInfo))
      {
        argData["Type"] = kslicer::TextureDescriptorType(kslicer::ShaderTextureKind(k, k.texAccessInMemb, container.second.name));
      }
      else if(container.second.isTexture())
      {
        auto pAccessFlags = k.texAccessInMemb.find(container.second.name);
        if(pAccessFlags == k.texAccessInMemb.end() || pAccessFlags->second == TEX_ACCESS::TEX_ACCESS_SAMPLE)
        {
          argData["Type"] = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
        }
        else
        {
          argData["Type"] = "VK_DESCRIPTOR_TYPE_STORAGE_IMAGE";
        }
      }
      else if(container.second.isAccelStruct())
      {
        argData["Type"] = "VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR";
      }
      else
      {
        argData["Type"]  = "VK_DESCRIPTOR_TYPE_STORAGE_BUFFER";
      }

      kernelJson["Args"].push_back(argData);
      actualSize++;
    }

    {
      json temp;
      temp["IndirectDispatch"] = false; // because of 'Kernel.Hierarchy.IndirectDispatch' check
      kernelJson["Hierarchy"] = temp;
    }

    if(k.isIndirect)
    {
      json argData;
      argData["Name"]  = "m_indirectBuffer";
      argData["Type"]  = "VK_DESCRIPTOR_TYPE_STORAGE_BUFFER";
      argData["Flags"] = "VK_SHADER_STAGE_COMPUTE_BIT";
      argData["Id"]    = actualSize;
      argData["Count"] = "1";
      argData["IsTextureArray"] = false;
      argData["WithBuffRef"]    = false;
      kernelJson["Args"].push_back(argData);
      actualSize++;
    }

    kernelJson["ArgCount"] = actualSize;

    auto tidArgs = a_classInfo.GetKernelTIDArgs(k);
    std::vector<std::string> threadIdNamesList(tidArgs.size());
    assert(threadIdNamesList.size() <= 3);
    //assert(threadIdNamesList.size() > 0);

    // change threads/loops order if required
    //
    for(size_t i=0;i<tidArgs.size();i++)
    {
      uint32_t tid = std::min<uint32_t>(threadsOrder[i], tidArgs.size()-1);
      if(tidArgs[tid].loopIter.condKind == kslicer::KernelInfo::IPV_LOOP_KIND::LOOP_KIND_LESS_EQUAL)
        threadIdNamesList[i] = tidArgs[tid].loopIter.sizeText + "+1";
      else
        threadIdNamesList[i] = tidArgs[tid].loopIter.sizeText;
    }

    if(threadIdNamesList.size() > 0)
    {
      kernelJson["tidX"] = threadIdNamesList[0];
      const auto& loopX = tidArgs[std::min<uint32_t>(threadsOrder[0], tidArgs.size()-1)].loopIter; // same order as for 'tidX'
      kernelJson["begX"] = loopX.startText == "" ? "0" : loopX.startText;
      kernelJson["SmplX"] = IsZeroStartLoopStatement(loopX.startNode, compiler);
    }
    else
    {
      kernelJson["tidX"] = 1;
      kernelJson["begX"] = 0;
      kernelJson["SmplX"] = true;
    }

    if(threadIdNamesList.size() > 1)
    {
      kernelJson["tidY"] = threadIdNamesList[1];
      const auto& loopY = tidArgs[std::min<uint32_t>(threadsOrder[1], tidArgs.size()-1)].loopIter; // same order as for 'tidY'
      kernelJson["begY"] = loopY.startText == "" ? "0" : loopY.startText;
      kernelJson["SmplY"] = IsZeroStartLoopStatement(loopY.startNode, compiler);
    }
    else
    {
      kernelJson["tidY"] = 1;
      kernelJson["begY"] = 0;
      kernelJson["SmplY"] = true;
    }

    if(threadIdNamesList.size() > 2)
    {
      kernelJson["tidZ"] = threadIdNamesList[2];
      const auto& loopZ = tidArgs[std::min<uint32_t>(threadsOrder[2], tidArgs.size()-1)].loopIter; // same order as for 'tidZ'
      kernelJson["begZ"] = loopZ.startText == "" ? "0" : loopZ.startText;
      kernelJson["SmplZ"] = IsZeroStartLoopStatement(loopZ.startNode, compiler);
    }
    else
    {
      kernelJson["tidZ"] = 1;
      kernelJson["begZ"] = 0;
      kernelJson["SmplZ"] = true;
    }

    // put auxArgs to push constants
    //
    int sizeCurr = 0;
    kernelJson["AuxArgs"] = std::vector<std::string>();
    for(auto arg : auxArgs)
    {
      std::string typestr = kslicer::CleanTypeName(arg.type);
      json argData;
      argData["Name"] = arg.name;
      argData["Type"] = typestr;
      kernelJson["AuxArgs"].push_back(argData);
      sizeCurr += arg.size;
    }

    // identify wherther we nedd to add reduction pass after current kernel
    //
    json reductionVarNames = std::vector<json>();
    kslicer::uset<std::string> redArraysDone;
    for(const auto& var : k.subjectedToReduction)
    {
      if(a_classInfo.pShaderCC->SupportAtomicGlobal(var.second))
        continue;

      std::vector<std::string> buffNames = {var.second.tmpVarName};
      if(var.second.leftIsArray) // all accesses to the same array share temp buffers, one for each element
      {
        if(redArraysDone.find(var.second.arrayName) != redArraysDone.end())
          continue;
        redArraysDone.insert(var.second.arrayName);
        buffNames = var.second.arrayTmpBufferNames;
      }

      for(const auto& name : buffNames)
      {
        json varData;
        varData["Name"] = name;
        varData["Type"] = kslicer::CleanTypeName(var.second.dataType);
        reductionVarNames.push_back(varData);
      }
    }

    kernelJson["FinishRed"]    = (reductionVarNames.size() !=0);
    kernelJson["RedVarsFPNum"] = reductionVarNames.size();
    kernelJson["RedVarsFPArr"] = reductionVarNames;

    kernelJson["WGSizeX"]      = k.wgSize[0]; //
    kernelJson["WGSizeY"]      = k.wgSize[1]; //
    kernelJson["WGSizeZ"]      = k.wgSize[2]; //

    json allArgs = GetOriginalKernelJson(k, a_classInfo);
    kernelJson["OriginalArgs"] = allArgs;
    kernelJson["LastArgAll"]   = allArgs.size() - 1;

    data["Kernels"].push_back(kernelJson);
  }
  
  data["UseSubGroups"]  = useSubgroups;
  data["HashMapSubgroups"] = a_classInfo.hashMapSubgroups && !a_classInfo.hashMaps.empty();
  data["SubGroupSize"]  = subgroupMaxSize;

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  
  // check for cector-update functions
  data["UpdateVectorFun"] = std::vector<json>();
  {
    for(auto member : a_classInfo.dataMembers) 
    {
      if(!member.isContainer)
        continue;
      
      std::string funName = std::string("Update_") + member.name; 
      auto pUpdateFun = a_classInfo.allMemberFunctions.find(funName);
      if(pUpdateFun != a_classInfo.allMemberFunctions.end())
      {
        json fun;
        fun["Name"]       = funName;
        fun["VectorName"] = member.name;
        fun["TypeOfData"] = member.containerDataType;
        fun["NumParams"]  = pUpdateFun->second->getNumParams();
        fun["AppendId"]   = -1; // vector is tracked by 'CommitAppendedData()': copy only if the range fits its GPU buffer, otherwise defer to the commit
        for(const auto& vec : data["AppendVectors"])
          if(vec["Name"].get<std::string>() == member.name)
            fun["AppendId"] = vec["AppendId"];
        data["UpdateVectorFun"].push_back(fun);
        std::cout << "  [kslicer]: override '" << funName.c_str() << "' update member-function " << std::endl;
      }
    }
  }

  auto otherFeatures  = a_classInfo.globalDeviceFeatures;
  auto shaderFeatures = a_classInfo.globalShaderFeatures;
  bool useSubGroups   = false;
  for(auto k : a_classInfo.kernels)
  {
    shaderFeatures = shaderFeatures || k.second.shaderFeatures;
    useSubGroups = useSubGroups || k.second.enableSubGroups;
  }

  data["GlobalUseInt8"]    = shaderFeatures.useByteType;
  data["GlobalUseInt16"]   = shaderFeatures.useShortType;
  data["GlobalUseInt64"]   = shaderFeatures.useInt64Type;
  data["GlobalUseFloat64"] = shaderFeatures.useFloat64Type;
  data["GlobalUseHalf"]    = shaderFeatures.useHalfType;
  data["GlobalUseFloatAtomics"]  = shaderFeatures.useFloatAtomicAdd;
  data["GlobalUseDoubleAtomics"] = shaderFeatures.useDoubleAtomicAdd;
  data["GlobalUse8BitStorage"]  = shaderFeatures.use8BitStorage;
  data["GlobalUse16BitStorage"] = shaderFeatures.use16BitStorage;
  data["GlobalUseCoopVec"]      = shaderFeatures.useCoopVec;
  data["GlobalUseCoopMat"]      = shaderFeatures.useCoopMat;

  bool useScalarLayout = false; // at least one buffer in shaders is declared with scalar layout: VK_EXT_scalar_block_layout
  for(const auto& k : a_classInfo.kernels)
  {
    for(const auto& arg : k.second.args)
      useScalarLayout = useScalarLayout || (arg.IsPointer() && arg.scalarLayout);
    for(const auto& container : k.second.usedContainers)
    {
      auto pMember = a_classInfo.allDataMembers.find(container.second.name);
      if(pMember != a_classInfo.allDataMembers.end() && pMember->second.containerScalarLayout)
        useScalarLayout = true;
    }
  }
  data["GlobalUseScalarLayout"] = useScalarLayout || a_classInfo.uboScalarLayout;

  data["HasRTXAccelStruct"] = otherFeatures.useRTX;
  data["HasVarPointers"]    = (std::dynamic_pointer_cast<ClspvCompiler>(a_classInfo.pShaderCC) != nullptr) || otherFeatures.useVarPtr;
  data["HasSubGroups"]      = useSubGroups;
  data["SlangShaders"]      = (a_classInfo.pShaderCC->Name() == "slang" || a_classInfo.pShaderCC->Name() == "Slang" || a_classInfo.pShaderCC->Name() == "SLANG");

  data["MainFunctions"] = std::vector<json>();
  bool atLeastOneFullOverride = false;
  bool haveLocalContainers = false;

  size_t totalBuffersUsed     = 0;
  size_t totalTexCombinedUsed = 0;
  size_t totalTexStorageUsed  = 0;
  size_t totalTexArrayUsed    = 0;
  size_t totalAccels          = 0;
  
  // for impl, ds bindings
  //

  for(const auto& mainFunc : a_methodsToGenerate)
  {
    json data2;
    data2["Name"]                 = mainFunc.Name;
    data2["DescriptorSets"]       = std::vector<json>();
    data2["Decl"]                 = mainFunc.GeneratedDecl;
    data2["DeclOrig"]             = mainFunc.OriginalDecl;
    data2["LocalVarsBuffersDecl"] = std::vector<json>();
    if(mainFunc.megakernel.isMega)
    {
      data2["TS_START"]           = 0; // TODO: get MegaKernelId by name
      data2["TS_SIZE"]            = 1;
    }
    else
    {
      data2["TS_START"]           = mainFunc.startTSNumber;
      data2["TS_SIZE"]            = mainFunc.endTSNumber - mainFunc.startTSNumber;
    }

    atLeastOneCFIsRTV = atLeastOneCFIsRTV || (mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV);

    bool HasCPUOverride = HaveToBeOverriden(mainFunc, a_classInfo);
    data2["OverrideMe"] = HasCPUOverride;
    if(HasCPUOverride)
    {
      data2["FullImpl"] = GetJsonForFullCFImpl(mainFunc, a_classInfo, compiler);
      atLeastOneFullOverride = true;
    }
    data2["IsRTV"] = (mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV);

    for(const auto& v : mainFunc.Locals)
    {
      json local;
      local["Name"] = v.second.name;
      local["Type"] = kslicer::CleanTypeName(v.second.type);
      local["TransferDST"] = (v.second.name == "threadFlags"); // rtv thread flags
      data2["LocalVarsBuffersDecl"].push_back(local);
    }

    uint32_t inOutNum = 0;
    uint32_t inOutPod = 0;
    uint32_t inOutAll = 0;
    data2["InOutVars"]    = std::vector<json>();
    data2["InOutVarsPod"] = std::vector<json>(); //
    data2["InOutVarsAll"] = std::vector<json>(); //
    for(const auto& v : mainFunc.InOuts)
    {
      std::string typeName = kslicer::CleanTypeName(v.type);
      if(v.isPointer() && a_classInfo.pHostCC->IsCUDA())
        typeName += "*";

      json controlArg;
      controlArg["Name"] = v.name;
      if(v.isRef)
        controlArg["Type"] = typeName + "& ";
      else
        controlArg["Type"] = typeName;

      if((v.isThreadId || v.kind == DATA_KIND::KIND_POD || v.kind == DATA_KIND::KIND_UNKNOWN) && !a_classInfo.pShaderCC->IsISPC())
      {
        controlArg["IsTexture"] = false;
        controlArg["IsPointer"] = false;
        controlArg["IsConst"]   = v.isConst;
        data2["InOutVarsPod"].push_back(controlArg);
        data2["InOutVarsAll"].push_back(controlArg);
        inOutPod++;
        inOutAll++;
      }
      else
      {
        controlArg["IsTexture"] = v.isTexture();
        controlArg["IsPointer"] = v.isPointer();
        controlArg["IsConst"]   = v.isConst;
        data2["InOutVars"].push_back(controlArg);
        data2["InOutVarsAll"].push_back(controlArg);
        inOutNum++;
        inOutAll++;
      }
    }

    data2["InOutVarsNumPod"] = inOutPod;
    data2["InOutVarsNumAll"] = inOutAll;
    data2["InOutVarsNum"]    = inOutNum;
    data2["InOutVarsLast"]   = mainFunc.InOuts.size()-1;

    std::vector<std::string> localContainersPreCFName;
    std::set<std::string>    localContainersPreCFNameSet;

    for(size_t i=mainFunc.startDSNumber; i<mainFunc.endDSNumber; i++)
    {
      auto& dsArgs = a_classInfo.allDescriptorSetsInfo[i];
      //std::cout << "[ds bindings] kname = " << dsArgs.originKernelName.c_str() << std::endl;

      const auto pFoundKernel   = a_classInfo.FindKernelByName(dsArgs.originKernelName);
      const bool internalKernel = (a_classInfo.kernels.find(dsArgs.originKernelName) == a_classInfo.kernels.end());
      const bool isServeceKernel = kslicer::GetAllServiceKernels().count(dsArgs.originKernelName) > 0;
      const bool isMegaKernel   = internalKernel || isServeceKernel ? false : pFoundKernel->second.isMega;

      json local;
      local["Id"]         = i;
      local["KernelName"] = dsArgs.kernelName;
      local["Layout"]     = dsArgs.kernelName + "DSLayout";
      local["Args"]       = std::vector<json>();
      local["ArgNames"]   = std::vector<std::string>();
      local["IsServiceCall"] = dsArgs.isService;
      local["IsVirtual"]     = false;
      if (pFoundKernel)
          local["EnableBlockExpansion"] = pFoundKernel->second.be.enabled;

      uint32_t realId = 0;
      for(size_t j=0;j<dsArgs.descriptorSetsInfo.size();j++)
      {
        if(!internalKernel && !isServeceKernel && !a_classInfo.pShaderCC->IsISPC() && pFoundKernel)
        {
          const bool ignoreArg = IgnoreArgForDS(j, dsArgs.descriptorSetsInfo, pFoundKernel->second.args, pFoundKernel->second.name, (pFoundKernel->second.pattern == kslicer::PATTERN_TP::PATTERN_RTV));
          if(ignoreArg && !isMegaKernel)
            continue;
        }
        
        bool accesedWithBufferRef = false;
        auto pFound = a_classInfo.allDataMembers.find(dsArgs.descriptorSetsInfo[j].name);
        if(pFound != a_classInfo.allDataMembers.end())
          accesedWithBufferRef = pFound->second.bindWithRef;

        if(accesedWithBufferRef)
          continue;

        std::string dsArgName  = kslicer::GetDSArgName(mainFunc.Name, dsArgs.descriptorSetsInfo[j], a_classInfo.megakernelRTV && (mainFunc.pattern == PATTERN_TP::PATTERN_RTV));
        auto posBegin = dsArgName.find("m_vdata.");
        if(posBegin != std::string::npos)
        {
          std::string dsArhgName2 = dsArgName.substr(posBegin + 8);
          auto pLocalContainer = mainFunc.localContainers.find(dsArhgName2);
          if(pLocalContainer != mainFunc.localContainers.end())
          {
            dsArgName = "m_vdata.localTemp";
            haveLocalContainers = true;
            auto pFoundInSet = localContainersPreCFNameSet.find(dsArhgName2);
            if(pFoundInSet == localContainersPreCFNameSet.end()) {
              localContainersPreCFName.push_back(dsArhgName2);
              localContainersPreCFNameSet.insert(dsArhgName2);
            }
          }
        }
        
        json arg;
        arg["Id"]            = realId;
        arg["Name"]          = dsArgName;
        arg["NameOriginal"]  = dsArgs.descriptorSetsInfo[j].name;
        arg["AppendGroup"]   = -1; // member vector tracked by 'CommitAppendedData()': its binding is updated when the group is re-allocated
        if(dsArgName.find("m_vdata.") == 0)
        {
          auto pTracked = appendGroupOfVector.find(dsArgName.substr(8));
          if(pTracked != appendGroupOfVector.end())
            arg["AppendGroup"] = pTracked->second;
        }
        arg["Offset"]        = 0;
        arg["IsTexture"]     = dsArgs.descriptorSetsInfo[j].isTexture();
        arg["IsAccelStruct"] = dsArgs.descriptorSetsInfo[j].isAccelStruct();
        arg["IsTextureArray"]= (dsArgs.descriptorSetsInfo[j].kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY);
        if(arg["IsTextureArray"])
          hasTextureArray = true;

        if(dsArgs.descriptorSetsInfo[j].kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED)
        {
          arg["IsTexture"]     = true;
          arg["IsAccelStruct"] = false;
          arg["AccessLayout"]  = "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL";
          arg["AccessDSType"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
          arg["SamplerName"]   = std::string("m_vdata.") + dsArgs.descriptorSetsInfo[j].name + "Sampler";
          totalTexCombinedUsed++;
        }
        else if(dsArgs.descriptorSetsInfo[j].kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
        {
          arg["IsTexture"]     = false;
          arg["IsTextureArray"]= true;
          arg["IsAccelStruct"] = false;
          arg["AccessLayout"]  = "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL";
          arg["AccessDSType"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
          arg["SamplerName"]   = std::string("m_vdata.") + dsArgs.descriptorSetsInfo[j].name + "ArraySampler";
          totalTexArrayUsed++;
          hasTextureArray = true;
        }
        else if(dsArgs.descriptorSetsInfo[j].isTexture())
        {
          bool isConst = dsArgs.descriptorSetsInfo[j].isConst;
          auto pMember = a_classInfo.allDataMembers.find(dsArgName);
          if(pMember != a_classInfo.allDataMembers.end() && pMember->second.IsUsedTexture())
            isConst = (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_SAMPLE) ||
                      (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_READ)   ||
                      (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_NOTHING);

          auto texDSInfo = ObtainDSTextureAccessArg(a_classInfo, pFoundKernel->second, j, isConst);
          arg["AccessLayout"] = texDSInfo.accessLayout;
          arg["AccessDSType"] = texDSInfo.accessDSType;
          arg["SamplerName"]  = texDSInfo.SamplerName;
          totalTexStorageUsed++;
          totalTexCombinedUsed++;
        }
        else if(dsArgs.descriptorSetsInfo[j].isAccelStruct())
        {
          //std::cout << "[kslicer error]: passing acceleration structures to kernel arguments is not yet implemented" << std::endl;
          data["HasRTXAccelStruct"] = true; // check that thius is for RTX a_classInfo.composPrefix.empty();
          totalAccels++;
        }
        else
          totalBuffersUsed++;

        local["Args"].push_back(arg);
        local["ArgNames"].push_back(dsArgs.descriptorSetsInfo[j].name);
        realId++;
      }

      if(!internalKernel && !isMegaKernel) // seems for MegaKernel these containers are already in 'dsArgs.descriptorSetsInfo'
      {
        for(const auto& container : pFoundKernel->second.usedContainers) // add all class-member vectors bindings
        {
          if(container.second.bindWithRef) // do not pass it to shader via descriptor set because we pass it with separate buffer reference
            continue;

          json arg;
          arg["Id"]            = realId;
          arg["Name"]          = "m_vdata." + container.second.name;
          arg["NameOriginal"]  = container.second.name;
          arg["AppendGroup"]   = -1;
          arg["IsTexture"]     = container.second.isTexture();
          arg["IsAccelStruct"] = container.second.isAccelStruct();
          arg["IsTextureArray"]= false;

          if(container.second.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED)
          {
            arg["IsTexture"]     = true;
            arg["IsAccelStruct"] = false;
            arg["AccessLayout"]  = "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL";
            arg["AccessDSType"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
            arg["SamplerName"]   = std::string("m_vdata.") + container.second.name + "Sampler";
            totalTexCombinedUsed++;
          }
          else if(container.second.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
          {
            arg["IsTexture"]     = false;
            arg["IsTextureArray"]= true;
            arg["IsAccelStruct"] = false;
            arg["AccessLayout"]  = "VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL";
            arg["AccessDSType"]  = "VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER";
            arg["SamplerName"]   = std::string("m_vdata.") + container.second.name + "ArraySampler";
            totalTexArrayUsed++;
            hasTextureArray = true;
          }
          else if(container.second.isTexture())
          {
            auto pMember = a_classInfo.allDataMembers.find(container.second.name);
            bool isConst = (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_SAMPLE) ||
                           (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_READ)   ||
                           (pMember->second.tmask == TEX_ACCESS::TEX_ACCESS_NOTHING);
            auto texDSInfo = ObtainDSTextureAccessMemb(a_classInfo, pFoundKernel->second, container.second.name, isConst);
            arg["AccessLayout"] = texDSInfo.accessLayout;
            arg["AccessDSType"] = texDSInfo.accessDSType;
            arg["SamplerName"]  = texDSInfo.SamplerName;
            totalTexStorageUsed++;
            totalTexCombinedUsed++;
          }
          else if(container.second.isAccelStruct())
          {
            data["HasRTXAccelStruct"] = true;
            arg["Name"] = container.second.name; // remove m_vdata."
            totalAccels++;
          }
          else // buffer
          {
            if(container.second.isSetter)
              arg["Name"] = container.second.setterPrefix + "Vulkan." + container.second.setterSuffix;
            else
            {
              auto pTracked = appendGroupOfVector.find(container.second.name);
              if(pTracked != appendGroupOfVector.end())
                arg["AppendGroup"] = pTracked->second;
            }
            totalBuffersUsed++;
          }

          local["Args"].push_back(arg);
          local["ArgNames"].push_back(container.second.name);
          realId++;
        }

        if(pFoundKernel->second.isIndirect)
        {
          json arg;
          arg["Id"]        = realId;
          arg["Name"]      = "m_indirect";
          arg["AppendGroup"]   = -1;
          arg["IsTexture"]     = false;
          arg["IsTextureArray"]= false;
          arg["IsAccelStruct"] = false;

          local["Args"].push_back(arg);
          local["ArgNames"].push_back("m_indirect");
          realId++;
        }

        local["IsVirtual"] = false;
      }

      local["ArgNumber"] = realId;
      data2["DescriptorSets"].push_back(local);
    }
    //debug.close();
    
    data2["LocalContainers"] = std::vector<json>();
    for(const auto& localContainerName : localContainersPreCFName)
    {
      auto pContainer = mainFunc.localContainers.find(localContainerName);
      if(pContainer != mainFunc.localContainers.end()) {
        json offsetData;
        offsetData["Name"]     = pContainer->second.name;
        offsetData["ContType"] = pContainer->second.containerType;
        offsetData["DataType"] = pContainer->second.containerDataType;
        data2["LocalContainers"].push_back(offsetData);
      }
    }

    data2["MainFuncDeclCmd"]      = mainFunc.GeneratedDecl;
    data2["MainFuncTextCmd"]      = mainFunc.CodeGenerated;
    data2["CallsBlockExpansion"]  = mainFunc.callsBlockExpansion;
    data2["ReturnType"]           = mainFunc.ReturnType;
    data2["IsVoid"]               = (mainFunc.ReturnType == "void");
    data2["IsRTV"]                = (mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV);
    data2["IsMega"]               = a_classInfo.megakernelRTV && (mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV);
    data2["NeedThreadFlags"]      = (mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV); // a_classInfo.NeedThreadFlags();
    data2["NeedToAddThreadFlags"] = mainFunc.needToAddThreadFlags;
    data2["DSId"]                 = mainFunc.startDSNumber;
    if(mainFunc.megakernel.isMega)
    {
      data2["TS_START"]           = 0; // TODO: get MegaKernelId by name
      data2["TS_SIZE"]            = 1;
    }
    else
    {
      data2["TS_START"]           = mainFunc.startTSNumber;
      data2["TS_SIZE"]            = mainFunc.endTSNumber - mainFunc.startTSNumber;
    }
    data2["MegaKernelCall"]       = mainFunc.MegaKernelCall;
    data2["UseRayGen"]            = mainFunc.megakernel.enableRTPipeline;
    data2["UseRayGen"]            = mainFunc.megakernel.enableRTPipeline;
    data2["UsePersistentThreads"] = mainFunc.usePersistentThreads;
    data["MainFunctions"].push_back(data2);
  }
  
  data["IsRTV"]  = atLeastOneCFIsRTV;
  data["IsMega"] = a_classInfo.megakernelRTV;

  data["TotalBuffersUsed"]     = totalBuffersUsed;
  data["TotalTexCombinedUsed"] = totalTexCombinedUsed;
  data["TotalTexStorageUsed"]  = totalTexStorageUsed;
  data["TotalTexArrayUsed"]    = totalTexArrayUsed;
  data["TotalAccels"]          = totalAccels;
  data["HasTextureArray"]      = hasTextureArray;
  data["HasIntersectionShaders"] = hasIntersectionShaders;
  data["TotalKernels"]           = currKernels.size();
  data["HaveLocalContainers"]    = haveLocalContainers;

  data["HasFullImpl"] = atLeastOneFullOverride;
  if(atLeastOneFullOverride && a_classInfo.ctors.size() == 0)
  {
    std::cout << "[kslicer warning]: " << "class '" << a_classInfo.mainClassName << "' has Control Functions to override, but does not have any declared constructots" << std::endl;
    std::cout << "[kslicer warning]: " << "at least one constructor should be declared to succsesfully generate factory function for generated class" << std::endl;
  }

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  data["DescriptorSetsAll"] = std::vector<json>();
  for(size_t i=0; i< a_classInfo.allDescriptorSetsInfo.size();i++)
  {
    const auto& dsArgs = a_classInfo.allDescriptorSetsInfo[i];
    json local;
    local["Id"]         = i;
    local["IsMega"]     = dsArgs.isMega;
    local["Layout"]     = dsArgs.kernelName + "DSLayout";
    local["Name"]       = dsArgs.kernelName;
    data["DescriptorSetsAll"].push_back(local);
  }

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  data["SettersDecl"] = std::vector<std::string>();
  data["SetterFuncs"] = std::vector<std::string>();
  data["SetterVars"]  = std::vector<std::string>();

  for(const auto& s : a_classInfo.m_setterStructDecls)
    data["SettersDecl"].push_back(s);

  for(const auto& s : a_classInfo.m_setterFuncDecls)
    data["SetterFuncs"].push_back(s);

  for(const auto& kv : a_classInfo.m_setterVars)
  {
    json local;
    local["Type"] = kslicer::CleanTypeName(kv.second);
    local["Name"] = kv.first;
    data["SetterVars"].push_back(local);
  }

  // declarations of struct, constants and typedefs inside class
  //
  auto excludedNames = a_classInfo.GetExcludedNames();
  data["ClassDecls"]   = std::vector<json>();
  data["StructChecks"] = std::vector<json>();

  // layout is checked only for types of data which the host copies to the device: elements of vectors, members (UBO), arguments
  // of kernels and structs inside them; other structs may differ on purpose (a smaller struct under '#ifdef KERNEL_SLICER')
  std::set<std::string> sharedTypes;
  for(const auto& member : a_classInfo.dataMembers)
  {
    sharedTypes.insert(kslicer::CleanTypeName(member.type));
    if(member.isContainer || member.isArray)
      sharedTypes.insert(kslicer::CleanTypeName(member.containerDataType));
  }
  for(const auto& kernel : a_classInfo.kernels)
    for(const auto& arg : kernel.second.args)
      sharedTypes.insert(kslicer::CleanTypeName(arg.type));
  for(bool added = true; added; ) // fields of shared structs are shared too
  {
    added = false;
    for(const auto& decl : usedDecl)
    {
      const auto* pRecord = (decl.kind == DECL_IN_CLASS::DECL_STRUCT) ? llvm::dyn_cast_or_null<clang::RecordDecl>(decl.astNode) : nullptr;
      const auto* pDef    = (pRecord != nullptr) ? pRecord->getDefinition() : nullptr;
      if(pDef == nullptr || sharedTypes.find(kslicer::CleanTypeName(decl.type)) == sharedTypes.end())
        continue;
      for(const auto* pField : pDef->fields())
      {
        const clang::Type* pType = pField->getType()->getBaseElementTypeUnsafe();
        if(const auto* pFieldRecord = pType->getAsRecordDecl(); pFieldRecord != nullptr && pFieldRecord->getIdentifier() != nullptr)
          added = sharedTypes.insert(pFieldRecord->getNameAsString()).second || added;
      }
    }
  }

  for(const auto decl : usedDecl)
  {
    if(!decl.extracted)
      continue;
    if(excludedNames.find(decl.type) != excludedNames.end())
      continue;

    json c_decl;
    c_decl["InClass"] = decl.inClass;
    c_decl["IsType"]  = (decl.kind == DECL_IN_CLASS::DECL_STRUCT);
    c_decl["IsTdef"]  = (decl.kind == DECL_IN_CLASS::DECL_TYPEDEF); // || (decl.kind == DECL_IN_CLASS::DECL_TYPEDEF);
    c_decl["Type"]    = kslicer::CleanTypeName(decl.type);
    c_decl["Text"]    = a_classInfo.pShaderCC->PrintHeaderDecl(decl, compiler, a_classInfo.pShaderFuncRewriter);
    c_decl["Type"]    = kslicer::CleanTypeName(decl.type);

    data["ClassDecls"].push_back(c_decl);

    // layout of the struct as kslicer saw it: the generated host code checks it, because shaders were made for this layout
    // (it depends on defines, for example 'CUDA_MATH')
    const auto* pRecord = (decl.kind == DECL_IN_CLASS::DECL_STRUCT) ? llvm::dyn_cast_or_null<clang::RecordDecl>(decl.astNode) : nullptr;
    const auto* pDef    = (pRecord != nullptr) ? pRecord->getDefinition() : nullptr;
    if(pDef != nullptr && pDef->getIdentifier() != nullptr && !pDef->isDependentType() && !pDef->isInvalidDecl() && IsVisibleFromMainClassHeader(pDef, a_classInfo, compiler) &&
       sharedTypes.find(kslicer::CleanTypeName(decl.type)) != sharedTypes.end())
    {
      const clang::ASTContext&      astContext = compiler.getASTContext();
      const clang::ASTRecordLayout& layout     = astContext.getASTRecordLayout(pDef);
      const auto* pCXX = llvm::dyn_cast<clang::CXXRecordDecl>(pDef);
      json check;
      check["HostType"] = pDef->getQualifiedNameAsString(); // 'Class::Type' for types nested in classes
      check["Size"]     = layout.getSize().getQuantity();
      check["Fields"]   = std::vector<json>();
      if(pCXX == nullptr || pCXX->isStandardLayout()) // 'offsetof' is defined for standard layout types only
      {
        for(const auto* pField : pDef->fields())
        {
          if(pField->isBitField() || pField->getName().empty() || pField->getAccess() != clang::AS_public) // offsetof of private fields can't be taken
            continue;
          json field;
          field["Name"]   = pField->getNameAsString();
          field["Offset"] = layout.getFieldOffset(pField->getFieldIndex())/8;
          check["Fields"].push_back(field);
        }
      }
      data["StructChecks"].push_back(check);
    }
  }

    // check for CommitDeviceData and GetExecutionTime and other specific functions
  {
    auto pCommit  = a_classInfo.allMemberFunctions.find("CommitDeviceData");
    auto pGetTime = a_classInfo.allMemberFunctions.find("GetExecutionTime");
    auto pUpdPOD  = a_classInfo.allMemberFunctions.find("UpdateMembersPlainData");
    auto pUpdVec  = a_classInfo.allMemberFunctions.find("UpdateMembersVectorData");
    auto pUpdTex  = a_classInfo.allMemberFunctions.find("UpdateMembersTextureData");
    auto pScnRstr = a_classInfo.allMemberFunctions.find("SceneRestrictions");
    auto pNameFn  = a_classInfo.allMemberFunctions.find("Name");

    auto pResDir  = a_classInfo.allMemberFunctions.find("GetResourcesRootDir");

    auto pNamePBI  = a_classInfo.allMemberFunctions.find("ProgressBarStart");
    auto pNamePBA  = a_classInfo.allMemberFunctions.find("ProgressBarAccum");
    auto pNamePBD  = a_classInfo.allMemberFunctions.find("ProgressBarDone");

    data["HasProgressBar"] = (pNamePBI != a_classInfo.allMemberFunctions.end()) && (pNamePBA != a_classInfo.allMemberFunctions.end()) && (pNamePBD != a_classInfo.allMemberFunctions.end());


    if(pCommit == a_classInfo.allMemberFunctions.end())
      std::cout << "  [kslicer]: warning, can't find fuction 'CommitDeviceData', you should define it: 'virtual void CommitDeviceData(){}'" << std::endl;
    else
    {
      if(!pCommit->second->isVirtual())
        std::cout << "  [kslicer]: warning, function 'CommitDeviceData' should be virtual" << std::endl;
    }

    if(pGetTime == a_classInfo.allMemberFunctions.end())
      std::cout << "  [kslicer]: warning, can't find fuction 'GetExecutionTime', you should define it: 'virtual void GetExecutionTime(const char* a_funcName, float a_out[4]){}'" << std::endl;
    else
    {
      if(!pGetTime->second->isVirtual())
        std::cout << "  [kslicer]: warning, function 'GetExecutionTime' should be virtual" << std::endl;
    }
    
    data["DefineGetTempBufferSize"] = false;

    auto pGetTempByfferSize  = a_classInfo.allMemberFunctions.find("GetTempBufferSize");
    if(haveLocalContainers && pGetTempByfferSize == a_classInfo.allMemberFunctions.end())
    {
      std::cout << "  [kslicer]: warning, can't find fuction 'GetTempBufferSize', you should define it: 'virtual size_t GetTempBufferSize() const { return ... ; }'" << std::endl;
      std::cout << "  [kslicer]: it will be used for local vectors of a control function " << std::endl;
      data["DefineGetTempBufferSize"] = true;
    }

    //if(pResDir == a_classInfo.allMemberFunctions.end())
    //  std::cout << "  [kslicer]: warning, can't find fuction 'GetResourcesRootDir', you should define it: 'virtual std::string GetResourcesRootDir(){}'" << std::endl;
    //else
    //{
    //  if(!pResDir->second->isVirtual())
    //    std::cout << "  [kslicer]: warning, function 'GetResourcesRootDir' should be virtual" << std::endl;
    //}

    if(pUpdPOD != a_classInfo.allMemberFunctions.end())
    {
      if(!pUpdPOD->second->isVirtual())
        std::cout << "  [kslicer]: warning, function 'UpdateMembersPlainData' should be virtual" << std::endl;
    }

    if(pUpdVec != a_classInfo.allMemberFunctions.end())
    {
      if(!pUpdVec->second->isVirtual())
        std::cout << "  [kslicer]: warning, function 'UpdateMembersVectorData' should be virtual" << std::endl;
    }

    if(pUpdTex != a_classInfo.allMemberFunctions.end())
    {
      if(!pUpdTex->second->isVirtual())
        std::cout << "  [kslicer]: warning, function 'UpdateMembersTextureData' should be virtual" << std::endl;
    }

    if(pScnRstr == a_classInfo.allMemberFunctions.end() && atLeastOneCFIsRTV)
    {
      std::cout << "  [kslicer]: warning, function 'SceneRestrictions' is not found. It would be generated by kernel_slicer." << std::endl;
      std::cout << "  [kslicer]: you may add this function in base class or override it in derived class (derived from generated class)." << std::endl;
    }

    data["HasNameFunc"]               = (pNameFn != a_classInfo.allMemberFunctions.end());
    data["HasCommitDeviceFunc"]       = (pCommit  != a_classInfo.allMemberFunctions.end());
    data["HasGetTimeFunc"]            = (pGetTime != a_classInfo.allMemberFunctions.end());

    data["HasGetResDirFunc"]          = (pResDir != a_classInfo.allMemberFunctions.end());

    data["UpdateMembersPlainData"]    = (pUpdPOD  != a_classInfo.allMemberFunctions.end());
    data["UpdateMembersVectorData"]   = (pUpdVec  != a_classInfo.allMemberFunctions.end());
    data["UpdateMembersTextureData"]  = (pUpdTex  != a_classInfo.allMemberFunctions.end());
    data["GenerateSceneRestrictions"] = (pScnRstr == a_classInfo.allMemberFunctions.end());
  }

  kslicer::AddGraphicsToHostJson(data, a_classInfo); // graphics pipeline, see graphics_pipeline.cpp
  return data;
}

bool ReplaceFirst(std::string& str, const std::string& from, const std::string& to);


nlohmann::json kslicer::PrepareUBOJson(MainClassInfo& a_classInfo,
                                       const std::vector<kslicer::DataMemberInfo>& a_dataMembers,
                                       const clang::CompilerInstance& compiler,
                                       const TextGenSettings& a_settings)
{
  nlohmann::json data;
  auto pShaderRewriter = a_classInfo.pShaderFuncRewriter;

  auto podMembers = filter(a_classInfo.dataMembers, [](auto& memb) { return !memb.isContainer; });
  uint32_t dummyCounter = 0;
  data["MainClassName"]   = a_classInfo.mainClassName;
  data["MainClassSuffix"] = a_classInfo.mainClassSuffix;
  data["MainClassSuffixLowerCase"] = ToLowerCase(a_classInfo.mainClassSuffix);
  data["UBOStructFields"] = std::vector<json>();
  data["ShaderGLSL"]      = a_classInfo.pShaderCC->IsGLSL();
  data["Hierarchies"]           = kslicer::PutHierarchiesDataToJson(a_classInfo.m_vhierarchy, compiler, a_classInfo);
  data["IntersectionHierarhcy"] = kslicer::FindIntersectionHierarchy(data["Hierarchies"]);
  data["UseRayGen"]       = a_settings.enableRayGen;
  data["UseMotionBlur"]   = a_settings.enableMotionBlur;
 
  // UBO with struct members which have the same layout in C++ and in scalar layout (but not in std430), like 'Camera m_cam;' with 'float3' fields,
  // or with structs which get padding fields (see GetStructPadding): UBO is declared with scalar layout in Slang and GLSL shaders; members are
  // ordered by their C++ alignment, so C++ struct does not have padding between them (size of a type is a multiple of its alignment) and
  // offsets of both layouts are the same
  //
  const bool slangCompute = (a_classInfo.pShaderCC->Name() == "Slang") && !a_classInfo.pShaderCC->IsWGPU();
  bool uboScalarLayout = false;
  for(const auto& member : podMembers)
    uboScalarLayout = uboScalarLayout || (member.scalarLayout && !member.isHostOnly);
  uboScalarLayout = uboScalarLayout && (slangCompute || a_classInfo.pShaderCC->IsGLSL());
  data["UBOScalarLayout"] = uboScalarLayout;
  a_classInfo.uboScalarLayout = uboScalarLayout;
  if(uboScalarLayout)
    std::stable_sort(podMembers.begin(), podMembers.end(), [](const auto& a, const auto& b) { return a.alignInBytes > b.alignInBytes; });

  if(a_settings.sortUBOMode != 0 && !uboScalarLayout) 
  {
    std::stable_sort(podMembers.begin(), podMembers.end(), [](const auto& a, const auto & b) { 
      if(a.sizeInBytes == b.sizeInBytes)
        return a.type < b.type; // sort second order by name
      else
        return a.sizeInBytes > b.sizeInBytes; // sort first order by size
    });
  }

  for(auto member : podMembers)
  {
    std::string typeStr = member.type;
    if(member.isArray)
      typeStr = typeStr.substr(0, typeStr.find("["));
    typeStr = pShaderRewriter->RewriteStdVectorTypeStr(typeStr);
    ReplaceFirst(typeStr, "const ", "");

    size_t sizeO = member.sizeInBytes;
    size_t sizeA = member.alignedSizeInBytes;

    // 3-component vectors take 12 bytes in std430, while host struct pads them to 16 with a dummy field: add the same padding in shaders
    const bool slangShaders = (a_classInfo.pShaderCC->Name() == "Slang") && !a_classInfo.pShaderCC->IsWGPU();
    const bool isVec3Member = (((typeStr == "vec3")   || (typeStr == "ivec3") || (typeStr == "uvec3")) && a_classInfo.pShaderCC->IsGLSL()) ||
                              (((typeStr == "float3") || (typeStr == "int3")  || (typeStr == "uint3")) && slangShaders);

    // scalar layout UBO: members are sorted by C++ alignment, so C++ and scalar offsets are the same without padding;
    // only 3-component vectors keep their 4-byte pad, which shaders also declare ('IsVec3')
    if(uboScalarLayout && !isVec3Member)
      sizeA = sizeO;

    json uboField;
    uboField["Type"]      = kslicer::CleanTypeName(typeStr);
    uboField["Name"]      = member.name;
    uboField["IsArray"]   = member.isArray;
    uboField["ArraySize"] = member.arraySize;
    uboField["IsDummy"]   = false;
    uboField["IsVec3"]    = isVec3Member;
    uboField["IsBool"]    = (typeStr == "bool" && !member.isArray); // 4 bytes in buffers on GPU
    uboField["IsContainerInfo"] = member.isContainerInfo;
    data["UBOStructFields"].push_back(uboField);

    while(sizeO < sizeA) // TODO: make this more effitient
    {
      std::stringstream strOut;
      strOut << "dummy" << dummyCounter;
      dummyCounter++;
      sizeO += sizeof(uint32_t);
      uboField["Type"]    = "uint";
      uboField["Name"]    = strOut.str();
      uboField["IsDummy"] = true;
      uboField["IsVec3"]  = false;
      data["UBOStructFields"].push_back(uboField);
    }

  }


  return data;
}
