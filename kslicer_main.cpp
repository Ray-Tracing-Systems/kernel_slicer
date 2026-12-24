#include <stdio.h>
#include <vector>
#include <system_error>
#include <iostream>
#include <fstream>
#include <filesystem>

#include "kslicer_containers.h"
#include "feature_status.h"
#include <iomanip>
#include <cctype>
#include <queue>

#include "llvm/TargetParser/Host.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/ADT/IntrusiveRefCntPtr.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FileSystem.h"

#include "clang/Basic/DiagnosticOptions.h"
#include "clang/Frontend/TextDiagnosticPrinter.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Basic/TargetOptions.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/FileManager.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/PreprocessorOptions.h"
#include "clang/Basic/Diagnostic.h"

#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTTypeTraits.h"
#include "clang/AST/DeclTemplate.h"

#include "clang/Parse/ParseAST.h"
#include "clang/Rewrite/Frontend/Rewriters.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "clang/Tooling/CommonOptionsParser.h"

#include "kslicer.h"
#include "kslicer_warnings.h"
#include "initial_pass.h"
#include "ast_matchers.h"
#include "class_gen.h"
#include "extractor.h"

//using namespace clang;
#include "template_rendering.h"

using kslicer::KernelInfo;
using kslicer::DataMemberInfo;

std::vector<std::string> ListProcessedFiles(nlohmann::json a_filesArray, std::filesystem::path optionsFolder)
{
  std::vector<std::string> allFiles;
  if(!a_filesArray.is_array())
    return allFiles;

  //std::filesystem::path optionsPath(a_optionsPath);
  //std::filesystem::path optionsFolder = optionsPath.parent_path();
  
  for(const auto& param : a_filesArray) 
  {
    std::filesystem::path path = std::filesystem::u8path((std::string)param);
    if(path.is_absolute())
      allFiles.push_back(path.string());
    else
    {
      std::filesystem::path fullPath = optionsFolder / path;
      allFiles.push_back(fullPath.string());
    }
  }
  return allFiles;
}

int parseVersionString(const std::string& s);

void debugPrintToFile(const std::vector<kslicer::FuncData>& a_functions, const char* a_filename)
{
  std::ofstream fout(a_filename);
  for(size_t i=0;i<a_functions.size(); i++)
  {
    fout << i << "\t" << a_functions[i].name.c_str() << " = " << a_functions[i].astNode << std::endl; 
  }
}

void debugPrintToFile(const std::vector<kslicer::DeclInClass>& a_decls, const char* a_filename)
{
  std::ofstream fout(a_filename);
  for(size_t i=0;i<a_decls.size(); i++)
  {
    fout << i << "\t" << a_decls[i].name.c_str() << " = " << a_decls[i].astNode << std::endl; 
  }
}

int main(int argc, const char **argv) 
{
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////
  std::cout << "[main]: work_dir = " << std::filesystem::current_path() << std::endl;
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////

  if (argc < 2)
  {
    std::cout << "Normal usage: kslicer <config.json> or kslicer -config <config.json> " << std::endl;
    return 1;
  }

  std::cout << "CMD LINE: " << std::endl;
  for(int i=0;i<argc;i++)
     std::cout << i << ": " << argv[i] << std::endl;
  std::cout << std::endl;
  
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// config
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// config
  
  // try to find config file
  //
  std::string optionsPath = "";
  {
    for(int argId = 1; argId < argc; argId++ )
    {
      if((std::string(argv[argId]) == "-options" || std::string(argv[argId]) == "-config")  && argId+1 < argc)
      {
        optionsPath = argv[argId+1];
        break;
      }
    }
  
    if(std::string(argv[1]).find(".json") != std::string::npos)
      optionsPath = argv[1];
  }
  
  kslicer::umap<std::string, std::string> defines;
  #if defined(_WIN32) && defined(KSLICER_USE_LLVM22)
  defines["_WIN32"] = "1";
  #endif

  kslicer::uset<std::string>              excludedCFSet;
  nlohmann::json inputOptions;
  bool emptyConfig = true; // need this because inputOptions["sms"] actually creates empty node and thing are not working
  std::ifstream ifs(optionsPath);
  if(optionsPath == "")
    std::cout << "[main]: config is missing, which is ok in general" << std::endl;
  else if(!ifs.is_open())
    std::cout << "[main]: warning, config is not found at '" << optionsPath.c_str() << "', is it ok?" << std::endl;
  else 
  {
    inputOptions = nlohmann::json::parse(ifs, nullptr, true, true);
    emptyConfig  = false;
  }

  auto paramsFromConfig = inputOptions["options"];
  auto inputDefines     = inputOptions["defines"];
  auto excludedCF       = inputOptions["excludedControlFunctions"];

  if(inputDefines != nullptr && !emptyConfig) {
    for(const auto& param : inputDefines.items()) 
      defines[param.key()] = param.value().is_string() ? param.value().get<std::string>() : "";
  }

  if (excludedCF.is_array() && !excludedCF.empty()) {
    for (const auto& param : excludedCF)
      if (param.is_string())
        excludedCFSet.insert(param.get<std::string>());
  }

  auto baseProjectPath = (optionsPath == "") ? std::filesystem::path(".") : std::filesystem::absolute(std::filesystem::path(optionsPath)).parent_path();
  if(inputOptions["baseDirectory"] != nullptr && !emptyConfig)
  {
    const std::string value = inputOptions["baseDirectory"];
    baseProjectPath = std::filesystem::absolute(baseProjectPath / value).lexically_normal();
  }

  std::vector<std::string> allFiles = ListProcessedFiles(inputOptions["source"], baseProjectPath);

  // options which may be specified several times (like '-intersectionWhiteList A -intersectionWhiteList B')
  // are written in config as arrays: "-intersectionWhiteList" : ["A", "B"]
  //
  kslicer::umap<std::string, std::string>     paramsFromConfigMap;
  std::vector<std::pair<std::string, std::string>> multiParams; // all key-value pairs in order: config first, command line next
  for(const auto& param : paramsFromConfig.items())
  {
    if(param.value().is_array())
    {
      for(const auto& elem : param.value())
        multiParams.push_back(std::make_pair(param.key(), elem.is_string() ? elem.get<std::string>() : elem.dump()));
      continue;
    }
    const std::string value = param.value().is_string() ? param.value().get<std::string>() : param.value().dump();
    paramsFromConfigMap[param.key()] = value;
    multiParams.push_back(std::make_pair(param.key(), value));
  }
  for(int argId = 1; argId+1 < argc; argId++)
    multiParams.push_back(std::make_pair(std::string(argv[argId]), std::string(argv[argId+1])));

  std::vector<std::string> ignoreFiles;
  std::vector<std::string> processFiles;
  std::vector<std::string> cppIncludesAdditional;
  std::filesystem::path    fileName;
  auto paramsFromCmdLine = ReadCommandLineParams(argc, argv, defines, fileName,  allFiles, ignoreFiles, processFiles, cppIncludesAdditional, paramsFromConfigMap);

  kslicer::umap<std::string, std::string> params;
  {
    for(const auto& param : paramsFromConfigMap)      // take params initially from config
      params[param.first] = param.second;

    for(const auto& param : paramsFromCmdLine)        // and overide them from command line
      params[param.first] = param.second;
  }

  auto additionalIcludes = inputOptions["additionaIncludes"];
  for(auto additionalIclude : additionalIcludes)
    cppIncludesAdditional.push_back(additionalIclude.get<std::string>());

  auto mainClassNode = inputOptions["mainClass"];
  if(mainClassNode.is_string())
    params["-mainClass"] = mainClassNode.get<std::string>();

  std::string              composeAPIName  = "";
  std::string              composeImplName = "";
  std::vector<std::string> composeIntersections;
  {
    auto composClassNodes = inputOptions["composClasses"];
    for(auto composNode : composClassNodes) {
      composeAPIName  = composNode["interface"];
      composeImplName = composNode["implementation"];
      break; // currently support only single composition
    }
  }
  
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// config
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// config

  std::filesystem::path mainFolderPath  = fileName.parent_path();
  std::string mainClassName   = "TestClass";
  std::string selfFolder      = "";
  std::string stdlibFolder    = "";
  std::string patternName     = "ipv";
  std::string shaderCCName    = "clspv";
  std::string suffix          = "_Generated";
  std::string shaderFolderPrefix    = "";

  uint32_t    threadsOrder[3] = {0,1,2};
  uint32_t    warpSize        = 32;
  bool        useCppInKernels = false;
  bool        halfFloatTextures  = false;
  bool        useMegakernel      = false;
  bool        usePersistentThreads = false;
  bool        enableSubGroupOps  = false;
  int         ispcThreadModel    = 0;
  bool        ispcExplicitIndices = false;
  bool        genGPUAPI           = false;

  if(params.find("-mainClass") != params.end())
    mainClassName = params["-mainClass"];

  if(params.find("-stdlibfolder") != params.end())
    stdlibFolder = params["-stdlibfolder"];

  if(params.find("-selfdir") != params.end())
    selfFolder = params["-selfdir"];

  if(params.find("-pattern") != params.end())
    patternName = params["-pattern"];

  if(params.find("-reorderLoops") != params.end())
    ReadThreadsOrderFromStr(params["-reorderLoops"], threadsOrder);

  if(params.find("-shaderCC") != params.end())
    shaderCCName = params["-shaderCC"];

  if(params.find("-shaderFolderPrefix") != params.end())
    shaderFolderPrefix = params["-shaderFolderPrefix"];

  if(suffix == "_Generated" && (shaderCCName == "ispc") || (shaderCCName == "ISPC"))
    suffix = "_ISPC";

  if(params.find("-warpSize") != params.end())
    warpSize = atoi(params["-warpSize"].c_str());

  int subgroupOption = -1;                                  // -1: not set, optimizations which are always correct are enabled if device supports subgroups
  if(params.find("-enableSubgroup") != params.end())
  {
    subgroupOption    = atoi(params["-enableSubgroup"].c_str());
    enableSubGroupOps = (subgroupOption != 0);
  }

  if(params.find("-halfTex") != params.end())
    halfFloatTextures = (params["-halfTex"] == "1");

  if(params.find("-megakernel") != params.end())
    useMegakernel = (params["-megakernel"] == "1");

  if(params.find("-persistent") != params.end())
    usePersistentThreads = (params["-persistent"] == "1");

  if(params.find("-cl-std=") != params.end())
    useCppInKernels = params["-cl-std="].find("++") != std::string::npos;
  else if(params.find("-cl-std") != params.end())
    useCppInKernels = params["-cl-std"].find("++") != std::string::npos;

  if(params.find("-ispc_threads") != params.end())
    ispcThreadModel = atoi(params["-ispc_threads"].c_str());

  if(params.find("-ispc_explicit_id") != params.end())
    ispcExplicitIndices = (atoi(params["-ispc_explicit_id"].c_str()) == 1);

  if(params.find("-composInterface") != params.end())
    composeAPIName = params["-composInterface"];

  if(params.find("-composImplementation") != params.end())
    composeImplName = params["-composImplementation"];

  if(params.find("-suffix") != params.end())
    suffix = params["-suffix"];

  if(params.find("-gen_gpu_api") != params.end())
    genGPUAPI = atoi(params["-gen_gpu_api"].c_str());

  kslicer::ShaderFeatures forcedFeatures;
  {
    if(params.find("-forceEnableHalf") != params.end())
      forcedFeatures.useHalfType = (atoi(params["-forceEnableHalf"].c_str()) == 1);
    if(params.find("-forceEnableInt8") != params.end())
      forcedFeatures.useByteType = (atoi(params["-forceEnableInt8"].c_str()) == 1);
    if(params.find("-forceEnableInt16") != params.end())
      forcedFeatures.useShortType = (atoi(params["-forceEnableInt16"].c_str()) == 1);
    if(params.find("-forceEnableInt64") != params.end())
      forcedFeatures.useInt64Type = (atoi(params["-forceEnableInt64"].c_str()) == 1);
    if(params.find("-force16bitStorage") != params.end())
      forcedFeatures.use16BitStorage = (atoi(params["-force16bitStorage"].c_str()) == 1);
    if(params.find("-force8bitStorage") != params.end())
      forcedFeatures.use8BitStorage = (atoi(params["-force8bitStorage"].c_str()) == 1);
  }

  kslicer::TextGenSettings textGenSettings;
  {
    if(params.find("-enable_motion_blur") != params.end())
      textGenSettings.enableMotionBlur = atoi(params["-enable_motion_blur"].c_str()) != 0;
    if(params.find("-force_ray_tracing_pipeline") != params.end())
    {
      bool isEnabled = (atoi(params["-force_ray_tracing_pipeline"].c_str()) != 0);
      textGenSettings.enableRayGen      = isEnabled;
      textGenSettings.enableRayGenForce = isEnabled;
    }
    else if(params.find("-enable_ray_tracing_pipeline") != params.end())
      textGenSettings.enableRayGen = (atoi(params["-enable_ray_tracing_pipeline"].c_str()) != 0) || textGenSettings.enableMotionBlur;
    if(params.find("-enable_callable_shaders") != params.end()) // enable_callable_shaders
      textGenSettings.enableCallable = (atoi(params["-enable_callable_shaders"].c_str()) != 0);
    if(params.find("-timestamps") != params.end())
      textGenSettings.enableTimeStamps = (atoi(params["-timestamps"].c_str()) != 0);
    if(params.find("-pipelinecache") != params.end())
      textGenSettings.usePipelineCache = (atoi(params["-pipelinecache"].c_str()) != 0);
    if(params.find("-gp_dynamic_rendering") != params.end())
      textGenSettings.gpDynamicRendering = (atoi(params["-gp_dynamic_rendering"].c_str()) != 0);
    if(params.find("-gp_optimal_layouts") != params.end())
      textGenSettings.gpOptimalLayouts = (atoi(params["-gp_optimal_layouts"].c_str()) != 0);
    textGenSettings.genSeparateGPUAPI = genGPUAPI;
    textGenSettings.interfaceName     = mainClassName;
    if(params.find("-makerInterfaceName") != params.end())
      textGenSettings.interfaceName = params["-makerInterfaceName"];
    if(params.find("-useCUB") != params.end())
      textGenSettings.useCUBforCUDA = (atoi(params["-useCUB"].c_str()) != 0);
    if(params.find("-skip_ubo_read") != params.end())
      textGenSettings.skipUBORead = atoi(params["-skip_ubo_read"].c_str());
    if(params.find("-const_ubo") != params.end())
      textGenSettings.uboIsAlwaysConst = (atoi(params["-const_ubo"].c_str()) != 0);
    if(params.find("-uniform_ubo") != params.end())
      textGenSettings.uboIsAlwaysUniform = (atoi(params["-uniform_ubo"].c_str()) != 0);
    if(params.find("-wgpu_ver") != params.end())
      textGenSettings.wgpu_ver = atoi(params["-wgpu_ver"].c_str());
    if(params.find("-fwdfundecl") != params.end())
      textGenSettings.fwdFunDeclarations = atoi(params["-fwdfundecl"].c_str());
    if(params.find("-auxshadercc") != params.end())
      textGenSettings.auxShaderCCOptions = params["-auxshadercc"];

    if(params.find("-cc") != params.end())
      textGenSettings.spirv_ver = parseVersionString(params["-cc"].c_str());
    else if(params.find("-spirv_ver") != params.end())
      textGenSettings.spirv_ver = parseVersionString(params["-spirv_ver"].c_str());
      
    if(params.find("-vulkan_ver") != params.end()) {
      textGenSettings.vulkan_ver = parseVersionString(params["-vulkan_ver"].c_str());
    }

    if(params.find("-bothrt") != params.end())
      textGenSettings.forceRTXProxy = (atoi(params["-bothrt"].c_str()) != 0);

    if(params.find("-sortubo") != params.end())
      textGenSettings.sortUBOMode = uint32_t(atoi(params["-sortubo"].c_str()));

    if(params.find("-mt_shader_compile") != params.end())
      textGenSettings.mtShaderCompile = (atoi(params["-mt_shader_compile"].c_str()) != 0);

    if(params.find("-skip_shader_includes") != params.end())
      textGenSettings.skipShaderIncludes = (atoi(params["-skip_shader_includes"].c_str()) != 0);
    #ifdef _WIN32
    textGenSettings.mtShaderCompile = false; // generated .bat scripts are always sequential, parallel build is implemented for Linux (bash) only
    #endif
  }

  // include and process folders
  //
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  
  std::vector<std::filesystem::path> ignoreFolders;
  std::vector<std::filesystem::path> processFolders;
  for(auto p : params)
  {
    std::string folderT = p.second;
    std::transform(folderT.begin(), folderT.end(), folderT.begin(), [](unsigned char c){ return std::tolower(c); });

    if(p.first.size() > 1 && p.first[0] == '-' && p.first[1] == 'I' && folderT == "ignore")
      ignoreFolders.push_back(p.first.substr(2));
    else if(p.first.size() > 1 && p.first[0] == '-' && p.first[1] == 'I' && folderT == "process")
      processFolders.push_back(p.first.substr(2));
  }

  for(auto folder : inputOptions["includeProcess"])
  {
    if(!folder.is_string())
      continue;

    std::filesystem::path path(folder.get<std::string>());
    if(!path.is_absolute())
      path = std::filesystem::absolute(baseProjectPath / path).lexically_normal();

    if(std::filesystem::exists(path) && std::filesystem::is_directory(path))
      processFolders.push_back(path);
    else
      std::cout << "[main]: bad folder from 'includeProcess' list: " << path.c_str() << std::endl;
  }

  for(auto folder : inputOptions["includeIgnore"])
  {
    if(!folder.is_string())
      continue;

    std::filesystem::path path(folder.get<std::string>());
    if(!path.is_absolute())
      path = std::filesystem::absolute(baseProjectPath / path).lexically_normal();

    if(std::filesystem::exists(path) && std::filesystem::is_directory(path))
      ignoreFolders.push_back(path);
    else
      std::cout << "[main]: bad folder from 'includeIgnore' list: " << path.c_str() << std::endl;
  }

  // make specific checks to be sure user don't include these files to hit project as normal files
  //
  processFolders.push_back(mainFolderPath);                    // always process all includes in main folder (?)
  kslicer::CheckInterlanIncInExcludedFolders(processFolders);  //
  
  ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  // CUDA back end: user code is parsed as the host compiler sees it in a CUDA build, with LiteMathCU.h (names and layout of types)
  //
  const bool isCudaLike = (shaderCCName == "cuda" || shaderCCName == "CUDA" || shaderCCName == "hip" || shaderCCName == "HIP" || shaderCCName == "musa" || shaderCCName == "MUSA");
  if(isCudaLike && defines.find("CUDA_MATH") == defines.end())
    defines["CUDA_MATH"] = "";

  const std::string fileNameStr = fileName.u8string(); // must outlive 'argsForClang' which stores pointer to it
  std::vector<const char*> argsForClang = ExcludeSlicerParams(argc, argv, params, fileNameStr.c_str(), defines);
  llvm::ArrayRef<const char*> args(argsForClang.data(), argsForClang.data() + argsForClang.size());

  // Make sure it exists
  std::ifstream fin(fileName.c_str());
  if(!fin.is_open())
  {
    std::cout << "[main]: error, input file " << fileName.c_str() << " not found!" << std::endl;
    return 1;
  }
  fin.close();

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  std::shared_ptr<kslicer::MainClassInfo> pImplPattern = std::make_shared<kslicer::MainClassInfo>();

  kslicer::MainClassInfo& inputCodeInfo = *pImplPattern;

  inputCodeInfo.ignoreFolders  = ignoreFolders;  // set shader folders
  inputCodeInfo.processFolders = processFolders; // set common C/C++ folders
  inputCodeInfo.ignoreFiles    = ignoreFiles;    // set exceptions for common C/C++ folders (i.e. processFolders)
  inputCodeInfo.processFiles   = processFiles;   // set exceptions for shader folders (i.e. ignoreFolders)
  inputCodeInfo.cppIncudes     = cppIncludesAdditional;
  inputCodeInfo.genGPUAPI      = genGPUAPI;
  inputCodeInfo.m_timestampPoolSize = textGenSettings.enableTimeStamps ? 0 : uint32_t(-1);

  if(shaderCCName == "glsl" || shaderCCName == "GLSL")
  {
    inputCodeInfo.pShaderCC = std::make_shared<kslicer::GLSLCompiler>(inputCodeInfo.mainClassSuffix);
    inputCodeInfo.pHostCC   = std::make_shared<kslicer::VulkanCodeGen>();
    inputCodeInfo.processFolders.push_back("include/");
  }
  else if(shaderCCName == "slang" || shaderCCName == "SLANG" || shaderCCName == "Slang" || shaderCCName == "cuda_slang")
  {
    inputCodeInfo.pShaderCC = std::make_shared<kslicer::SlangCompiler>(inputCodeInfo.mainClassSuffix);
    if(shaderCCName == "cuda_slang")
      inputCodeInfo.pHostCC = std::make_shared<kslicer::CudaCodeGen>("cuda"); 
    else
      inputCodeInfo.pHostCC = std::make_shared<kslicer::VulkanCodeGen>(); 
    inputCodeInfo.processFolders.push_back("include/");
  }
  else if(shaderCCName == "wgpu" || shaderCCName == "WebGPU" || shaderCCName == "WEBGPU")
  {
    inputCodeInfo.pShaderCC = std::make_shared<kslicer::SlangCompiler>(inputCodeInfo.mainClassSuffix, true);
    inputCodeInfo.pHostCC   = std::make_shared<kslicer::WGPUCodeGen>(); 
    inputCodeInfo.processFolders.push_back("include/");
  }
  else if(shaderCCName == "cuda" || shaderCCName == "CUDA" || shaderCCName == "hip" || shaderCCName == "HIP" || shaderCCName == "musa" || shaderCCName == "MUSA")
  {
    std::string actualCUDAType = "cuda";
    {
      if(shaderCCName == "hip" || shaderCCName == "HIP")
        actualCUDAType = "hip";
      else if(shaderCCName == "musa" || shaderCCName == "MUSA")
        actualCUDAType = "musa";
    }
    inputCodeInfo.pShaderCC = std::make_shared<kslicer::CudaCompiler>(inputCodeInfo.mainClassSuffix); 
    inputCodeInfo.pHostCC   = std::make_shared<kslicer::CudaCodeGen>(actualCUDAType);
    inputCodeInfo.processFolders.push_back("include/"); // used declarations of 'include/' are copied to kernels as other code (as for Slang)

    inputCodeInfo.placeVectorsInUBO = true;
  }
  else if(shaderCCName == "ispc" || shaderCCName == "ISPC")
  {
    auto pISPC = std::make_shared<kslicer::ISPCCompiler>(useCppInKernels, inputCodeInfo.mainClassSuffix);
    if(params.find("-ispc_target") != params.end())
      pISPC->m_target = params["-ispc_target"];
    if(params.find("-ispc_wave_chunk") != params.end())
      pISPC->m_waveChunk = std::max(1, atoi(params["-ispc_wave_chunk"].c_str()));
    if(params.find("-ispc_mega_chunk") != params.end())
      pISPC->m_megaChunk = std::max(1, atoi(params["-ispc_mega_chunk"].c_str()));
    inputCodeInfo.pShaderCC = pISPC;
    inputCodeInfo.pHostCC   = std::make_shared<kslicer::ISPCCodeGen>();
    if(params.find("-ispc_process_include") != params.end() && atoi(params["-ispc_process_include"].c_str()) != 0)
      inputCodeInfo.processFolders.push_back("include/"); // headers of 'include/' are rewritten as other code (as for Slang)
    else
      inputCodeInfo.ignoreFolders.push_back("include/");  // headers of 'include/' are written for ISPC and included to kernels as is
  }
  else
  {
    inputCodeInfo.pShaderCC = std::make_shared<kslicer::ClspvCompiler>(useCppInKernels, inputCodeInfo.mainClassSuffix);
    inputCodeInfo.pHostCC   = std::make_shared<kslicer::VulkanCodeGen>();
    inputCodeInfo.ignoreFolders.push_back("include/");
  }

  // override this parameter with value that we have read from commadn line
  if(params.find("-vec_in_ubo") != params.end())
    inputCodeInfo.placeVectorsInUBO = atoi(params["-vec_in_ubo"].c_str());

  if(params.find("-const_shit") != params.end())
    inputCodeInfo.shitIsAlwaysConst = (atoi(params["-const_shit"].c_str()) != 0);

  if(params.find("-atomicf_emul") != params.end())
  {
    const int requestedMode = atoi(params["-atomicf_emul"].c_str());
    inputCodeInfo.atomicFloatEmul     = (requestedMode != 0);
    inputCodeInfo.atomicFloatEmulMode = inputCodeInfo.atomicFloatEmul ? 2 : 0; // '-atomicf_emul 1' and '-atomicf_emul 2' are the same: CAS on 'uint' view of the buffer
    if(requestedMode == 1)                                                      // (the former 'spirv_asm' pointer cast implementation of mode 1 is removed: it does not work on Nvidia)
      std::cout << "[kslicer]: '-atomicf_emul 1' is the same as '-atomicf_emul 2' (float atomics via CAS on 'uint' view of the buffer)" << std::endl;
    const bool slangVulkan = (shaderCCName == "slang" || shaderCCName == "SLANG" || shaderCCName == "Slang");
    const bool glslVulkan  = (shaderCCName == "glsl"  || shaderCCName == "GLSL");
    if(inputCodeInfo.atomicFloatEmul && !slangVulkan && !glslVulkan)
    {
      std::cout << "[kslicer]: WARNING, '-atomicf_emul' is implemented for '-shaderCC slang' and '-shaderCC glsl' only and will be ignored" << std::endl;
      inputCodeInfo.atomicFloatEmul     = false;
      inputCodeInfo.atomicFloatEmulMode = 0;
    }
  }

  {
    const bool slangVulkan = (shaderCCName == "slang" || shaderCCName == "SLANG" || shaderCCName == "Slang");
    inputCodeInfo.hashMapSubgroups = slangVulkan && (subgroupOption != 0) && (textGenSettings.vulkan_ver >= 11); // subgroup operations are core in Vulkan 1.1
  }

  inputCodeInfo.halfFloatTextures    = halfFloatTextures;
  inputCodeInfo.megakernelRTV        = useMegakernel;
  if(params.find("-coop_matrix") != params.end())
    inputCodeInfo.coopMatrix         = (atoi(params["-coop_matrix"].c_str()) != 0);
  if(params.find("-litenn_coopvec") != params.end())
    inputCodeInfo.liteNNCoopVec      = (atoi(params["-litenn_coopvec"].c_str()) != 0);
  if(params.find("-cuda_async") != params.end())
    inputCodeInfo.cudaAsync          = (atoi(params["-cuda_async"].c_str()) != 0);
  inputCodeInfo.persistentRTV        = usePersistentThreads;
  if(usePersistentThreads && inputCodeInfo.pShaderCC->IsISPC())
  {
    std::cout << "[kslicer]: error, '-persistent 1' is not supported by ISPC back end" << std::endl;
    return 1;
  }
  inputCodeInfo.mainClassSuffix      = suffix;
  inputCodeInfo.shaderFolderPrefix   = shaderFolderPrefix;
  inputCodeInfo.globalShaderFeatures = forcedFeatures;
  
  // analize multiple definitions of args which can not be processed via hash-table params
  //

  std::vector<std::string> baseClases;

  for(const auto& keyVal : multiParams)
  {
    const std::string& key   = keyVal.first;
    const std::string& value = keyVal.second;
    if(key == "-intersectionShader") {
      std::string shaderClassAndFunc = value;
      auto splitPos = shaderClassAndFunc.find("::");
      std::string className = shaderClassAndFunc.substr(0, splitPos);
      std::string funcName  = shaderClassAndFunc.substr(splitPos + 2);
      inputCodeInfo.intersectionShaders.push_back( std::make_pair(className, funcName) );
    }
    else if(key == "-intersectionTriangle") {
      const std::string className = value;
      inputCodeInfo.intersectionTriangle.push_back( std::make_pair(className, className) );
    }
    else if(key == "-intersectionWhiteList") {
      const std::string className = value;
      inputCodeInfo.intersectionWhiteList.insert(className);
    }
    else if(key == "-intersectionBlackList") {
      const std::string className = value;
      inputCodeInfo.intersectionBlackList.insert(className);
    }
    else if (key == "-baseClass") {
      baseClases.push_back(value);
    }
    else if(key == "-with_buffer_reference")
    {
      const std::string buffName = value;
      if(buffName == "all")
        inputCodeInfo.withBufferReferenceAll = true;
      else if(buffName != "")
        inputCodeInfo.withBufferReference.insert(buffName);
    }
    else if(key == "-without_buffer_reference")
    {
      const std::string buffName = value;
      if(buffName != "")
        inputCodeInfo.withoutBufferReference.insert(buffName);
    }
    else if(key == "-typedef")
    {
      const std::string buffName = value;
      std::stringstream strIn(buffName);
      char original[64];
      char replace[64];
      strIn >> original >> replace;
      inputCodeInfo.userTypedefs.push_back(std::make_pair(std::string(original), std::string(replace)));
    }
    else if(key == "-intersectionShaderPlace")
    {
      composeIntersections.push_back(value);
    }
  }

  for(auto base : inputOptions["baseClasses"]) {
    if(base.is_string())
      baseClases.push_back(base.get<std::string>());
  }

  kslicer::IntersectionShader2 foundIntersectionShader;

  // read compos classes, intersection shaders and e.t.c
  {
    auto composClassNodes = inputOptions["composClasses"];
    for(auto composNode : composClassNodes) {
      composeAPIName  = composNode["interface"];
      composeImplName = composNode["implementation"];
      
      auto intersection = composNode["intersection"];
      if(intersection != nullptr)
      { 
        if(intersection["interface"] != nullptr && intersection["shader"] != nullptr) // old style intersection shader via VFH
        {
          std::string className = intersection["interface"];
          std::string funcName  = intersection["shader"];

          inputCodeInfo.intersectionShaders.push_back( std::make_pair(className, funcName) );
          composeIntersections.push_back(composeAPIName);
          composeIntersections.push_back(composeImplName);
  
          if(intersection["triangle"] != nullptr) {
            const std::string triClassName = intersection["triangle"];
            inputCodeInfo.intersectionTriangle.push_back(std::make_pair(className, className));
          }
        }
        else if(intersection["shader"] != nullptr)
        {
          kslicer::IntersectionShader2 shader;
          {            
            shader.shaderName = intersection["shader"];
            if(intersection["complete"] != nullptr) 
              shader.finishName = intersection["complete"];
            if(intersection["triangle"] != nullptr) 
              shader.triTagName = intersection["triangle"];
            if(intersection["buffer"] != nullptr)
              shader.bufferName = intersection["buffer"];
            if(intersection["accel"] != nullptr)
              shader.accObjName = intersection["accel"];
          }
          foundIntersectionShader = shader;
        } 

        if(intersection["whiteList"] != nullptr) {
          for(auto node : intersection["whiteList"]) 
            inputCodeInfo.intersectionWhiteList.insert(std::string(node)); 
        }

        if(intersection["blackList"] != nullptr) {
          for(auto node : intersection["blackList"])
            inputCodeInfo.intersectionBlackList.insert(std::string(node)); 
        }
        
      }
      break; // currently support only single composition
    }
  }

  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  std::unique_ptr<kslicer::MainClassInfo> pInputCodeInfoImpl = nullptr;

  // LLVM 22 TargetInfo borrows these options, so they must outlive the compiler.
  std::shared_ptr<clang::TargetOptions> pto = std::make_shared<clang::TargetOptions>();
  clang::CompilerInstance compiler;
  clang::DiagnosticOptions diagnosticOptions;
  compiler.createDiagnostics();  //compiler.createDiagnostics(argc, argv); //

  // Create an invocation that passes any flags to preprocessor
  clang::CompilerInvocation::CreateFromArgs(compiler.getInvocation(), args, compiler.getDiagnostics());

  // Set default target triple
  pto->Triple     = llvm::sys::getDefaultTargetTriple();
#ifdef KSLICER_USE_LLVM22
  clang::TargetInfo *pti = clang::TargetInfo::CreateTargetInfo(compiler.getDiagnostics(), *pto);
#else
  clang::TargetInfo *pti = clang::TargetInfo::CreateTargetInfo(compiler.getDiagnostics(), pto);
#endif
  compiler.setTarget(pti);
  compiler.getLangOpts().GNUMode = 1;
  compiler.getLangOpts().CXXExceptions = 1;
  compiler.getLangOpts().RTTI        = 1;
  compiler.getLangOpts().Bool        = 1;
  compiler.getLangOpts().CPlusPlus   = 1;
  compiler.getLangOpts().CPlusPlus14 = 1;
  compiler.getLangOpts().CPlusPlus17 = 1;
  compiler.getLangOpts().CPlusPlus11 = 1;
  compiler.createFileManager();
#ifdef KSLICER_USE_LLVM22
  compiler.createSourceManager();
#else
  compiler.createSourceManager(compiler.getFileManager());
#endif
  
  /////////////////////////////////////////////////////////////////////////////////////////////////// -stdlibFolder
  if(selfFolder != "")
    std::filesystem::current_path(selfFolder);

  // "requireFeatures" : ["scan", "rt_query_hw"]: stop if the selected back end does not support them, see doc/features.md
  if(inputOptions.contains("requireFeatures"))
  {
    std::vector<std::string> requiredFeatures;
    for(const auto& feature : inputOptions["requireFeatures"])
      requiredFeatures.push_back(feature.get<std::string>());
    if(!kslicer::CheckRequiredFeatures(requiredFeatures, shaderCCName, "doc/features.md"))
      return 1;
  }

  if(stdlibFolder == "")
  {
    std::filesystem::path currentPath  = std::filesystem::current_path();
    std::filesystem::path tinystl1Path = currentPath / std::filesystem::path("TINYSTL");
    std::filesystem::path tinystl2Path = currentPath.parent_path() / std::filesystem::path("TINYSTL");
    
    if(std::filesystem::exists(tinystl1Path) && std::filesystem::is_directory(tinystl1Path))
      stdlibFolder = tinystl1Path.string();
    else if(std::filesystem::exists(tinystl2Path) && std::filesystem::is_directory(tinystl2Path))
      stdlibFolder = tinystl2Path.string();
  }
  
  auto alreadyFound = std::find(inputCodeInfo.ignoreFolders.begin(), inputCodeInfo.ignoreFolders.end(), stdlibFolder);
  if(stdlibFolder != "" && alreadyFound == inputCodeInfo.ignoreFolders.end())
    inputCodeInfo.ignoreFolders.push_back(stdlibFolder);
  /////////////////////////////////////////////////////////////////////////////////////////////////// -stdlibFolder

  // (0) add path dummy include files for STL and e.t.c. (we don't want to parse actually std library)
  //
  auto& headerSearchOptions = compiler.getHeaderSearchOpts();
  headerSearchOptions.AddPath(stdlibFolder.c_str(), clang::frontend::Angled, false, false);
  for(const auto& includePath : processFolders)
    headerSearchOptions.AddPath(includePath.u8string().c_str(), clang::frontend::Angled, false, false);
  for(const auto& includePath : ignoreFolders)
    headerSearchOptions.AddPath(includePath.u8string().c_str(), clang::frontend::Angled, false, false);
  
  //headerSearchOptions.Verbose = 1;
  compiler.getPreprocessorOpts().UsePredefines = false;
  compiler.createPreprocessor(clang::TU_Complete);
  compiler.getPreprocessorOpts().UsePredefines = false;
  // register our header lister
  HeaderLister headerLister(&inputCodeInfo);
  compiler.getPreprocessor().addPPCallbacks(std::make_unique<HeaderLister>(headerLister));
  compiler.createASTContext();

  auto inputFile = compiler.getFileManager().getFileRef(fileName.u8string());
  if(!inputFile)
  {
    llvm::errs() << "error: cannot open " << fileName.u8string() << ": " << llvm::toString(inputFile.takeError()) << '\n';
    return 1;
  }
  compiler.getSourceManager().setMainFileID(compiler.getSourceManager().createFileID(*inputFile, clang::SourceLocation(), clang::SrcMgr::C_User));
  compiler.getDiagnosticClient().BeginSourceFile(compiler.getLangOpts(), &compiler.getPreprocessor());

  // init clang tooling
  //
  const std::string filenameString = fileName.u8string();
  std::vector<const char*> argv2 = {argv[0], filenameString.c_str()};
  std::vector<std::string> extraArgs; 
  extraArgs.reserve(256);
  for(auto p : params) {
    if(p.first.size() > 1 && p.first[0] == '-' && p.first[1] == 'I') {
      extraArgs.push_back(std::string("-extra-arg=") + p.first);
      argv2.push_back(extraArgs.back().c_str());
    }
  }
  for(const auto& includePath : processFolders) {
    extraArgs.push_back(std::string("-extra-arg=") + std::string("-I") + includePath.string());
    argv2.push_back(extraArgs.back().c_str());
  }
  for(const auto& includePath : ignoreFolders) {
    extraArgs.push_back(std::string("-extra-arg=") + std::string("-I") + includePath.string());
    argv2.push_back(extraArgs.back().c_str());
  }
  //if(optionsPath != "") 
  { 
    extraArgs.push_back(std::string("-extra-arg=") + std::string("-I") + stdlibFolder);
    argv2.push_back(extraArgs.back().c_str());
  }
  
  argv2.push_back("--");
  int argSize = argv2.size();

  llvm::cl::OptionCategory GDOpts("global-detect options");
  auto OptionsParser = clang::tooling::CommonOptionsParser::create(argSize, argv2.data(), GDOpts);        // clang 14
  clang::tooling::ClangTool Tool(OptionsParser->getCompilations(), OptionsParser->getSourcePathList());   // clang 14

  // (0) find all "Main" functions, a functions which call kernels. Kernels are also listed for each mainFunc;
  //
  std::vector<std::string> cfNames;
  cfNames.reserve(20);

  std::cout << "(0) Listing main functions of " << mainClassName.c_str() << std::endl;
  auto cfList = kslicer::ListAllMainRTFunctions(Tool, mainClassName, baseClases, compiler.getASTContext(), inputCodeInfo);
  
  // exclude some functions from cfList in we do not want to process them 

  for (auto it = cfList.begin(); it != cfList.end(); ) 
  {
    auto found = excludedCFSet.find(it->first);
    if (found != excludedCFSet.end())
      it = cfList.erase(it); 
    else
      ++it;
  }

  std::cout << "{" << std::endl;
  for(const auto& f : cfList)
  {
    std::cout << "  found " << f.first.c_str() << std::endl;
    cfNames.push_back(f.first);
  }
  std::cout << "}" << std::endl;
  std::cout << std::endl;

  inputCodeInfo.mainFunc.resize(cfList.size());
  inputCodeInfo.mainClassName     = mainClassName;
  inputCodeInfo.mainClassFileName = fileName;

  // groups of member vectors for 'CommitAppendedData()': each group has a separate memory allocation and is re-allocated as a whole,
  // "appendGroups" : { "geometry" : ["m_vertPos", "m_indices"], "materials" : ["m_materials"] }; other vectors form the group 'otherGroup'
  //
  if(inputOptions["appendGroups"].is_object())
  {
    for(const auto& group : inputOptions["appendGroups"].items())
    {
      std::vector<std::string> names;
      if(group.value().is_array())
      {
        for(const auto& name : group.value())
          if(name.is_string())
            names.push_back(name.get<std::string>());
      }
      else
        std::cout << "[kslicer]: WARNING, 'appendGroups/" << group.key().c_str() << "' must be an array of member vector names" << std::endl;
      inputCodeInfo.appendGroups.push_back(std::make_pair(group.key(), names));
    }
  }

  // groups whose vectors are copied entirely by every 'CommitAppendedData()' (data which is rebuilt rather than appended), 
  // "appendRewriteGroups" : ["otherGroup"]
  //
  if(inputOptions["appendRewriteGroups"].is_array())
  {
    for(const auto& name : inputOptions["appendRewriteGroups"])
      if(name.is_string())
        inputCodeInfo.appendRewriteGroups.insert(name.get<std::string>());
  }

  // create default Shader Rewriter, don't delete it please!
  //
  clang::Rewriter rewrite2;
  rewrite2.setSourceMgr(compiler.getSourceManager(), compiler.getLangOpts());
  inputCodeInfo.pShaderFuncRewriter = inputCodeInfo.pShaderCC->MakeFuncRewriter(rewrite2, compiler, &inputCodeInfo);
  
  // Parse code, initial pass
  //
  std::cout << "(1) Processing class '" << mainClassName.c_str() << "' with initial pass" << std::endl << "{"; // << std::endl;

  std::vector<std::string> composClassNames;
  {
    if(composeAPIName != "")
      composClassNames.push_back(composeAPIName);
    if(composeImplName != "")
      composClassNames.push_back(composeImplName);
   
    if(composeAPIName != "ISceneObject" && composeAPIName.find("ISceneObject") != std::string::npos) // need to add 'ISceneObject' if ISceneObject2 or ISceneObject_LiteRT or sms like that is used for API 
      composClassNames.push_back("ISceneObject");
  }

  kslicer::InitialPassASTConsumer firstPassData(cfNames, mainClassName, composClassNames, compiler, inputCodeInfo);
  firstPassData.rv.m_composImplName = composeImplName;
  // TODO: move this inside constructor ... 
  {
    for(size_t i=0;i<baseClases.size();i++) 
    { 
      std::string className = baseClases[i];
      firstPassData.rv.m_baseClassInfo[className] = kslicer::ClassInfo(className);
      firstPassData.rv.m_baseClassInfo[className].baseClassOrder = int(i);
    }
  }
  ParseAST(compiler.getPreprocessor(), &firstPassData, compiler.getASTContext());

  if(firstPassData.rv.mci.astNode == nullptr)
  {
    std::cout << "  [main]: critical error, main class '" << mainClassName.c_str() << "' not found" << std::endl;
    return 1;
  }

  // вызов compiler.getDiagnosticClient().EndSourceFile() 
  // обеспечивает корректное завершение обработки диагностических сообщений 
  // для текущего исходного файла в процессе компиляции с использованием Clang.
  compiler.getDiagnosticClient().EndSourceFile(); 
  
  // Process Inheritance
  //
  if(baseClases.size() != 0)
  { 
    std::vector<const clang::CXXRecordDecl*> aux_classes;
    aux_classes.reserve(firstPassData.rv.m_composedClassInfo.size());

    // Преобразование unordered_map в vector
    std::transform(firstPassData.rv.m_baseClassInfo.begin(), firstPassData.rv.m_baseClassInfo.end(), 
                   std::back_inserter(aux_classes), [](const auto& pair) { return pair.second.astNode; });

    auto sorted = kslicer::ExtractAndSortBaseClasses(aux_classes, firstPassData.rv.mci.astNode);
    for(size_t classOrder = 0; classOrder < sorted.size(); classOrder++) {
      const auto& baseClass = sorted[classOrder];
      auto typeName = baseClass->getQualifiedNameAsString();
      const auto& classInfo = firstPassData.rv.m_baseClassInfo[typeName]; // !!!!!
      kslicer::PerformInheritanceMerge(firstPassData.rv.mci, classInfo);
      inputCodeInfo.mainClassNames[typeName] = int(classOrder) + 1; 
    }
  }
  
  // Process Composition
  //
  auto pComposAPI  = firstPassData.rv.m_composedClassInfo.find(composeAPIName);
  auto pComposImpl = firstPassData.rv.m_composedClassInfo.find(composeImplName);
  kslicer::uset<std::string> myComposClassNames; 

  if(pComposAPI != firstPassData.rv.m_composedClassInfo.end() && pComposImpl != firstPassData.rv.m_composedClassInfo.end()) // if compos classes are found
  {
    // inheritance in the composed implementation: merge its base classes (nearest first, a derived class always
    // overrides its bases), then compose the merged class; base class names get the same prefix as the implementation
    for(const auto& baseName : firstPassData.rv.m_composImplBases)
    {
      kslicer::PerformInheritanceMerge(pComposImpl->second, firstPassData.rv.m_composedClassInfo[baseName]);
      composClassNames.push_back(baseName);
      myComposClassNames.insert(baseName);
    }

    std::string composMemberName = kslicer::PerformClassComposition(firstPassData.rv.mci, pComposAPI->second, pComposImpl->second);     // perform class composition
    inputCodeInfo.composImplASTNode = pComposImpl->second.astNode;
    for(const auto& name : composClassNames)
      inputCodeInfo.composPrefix[name] = composMemberName;
    
    myComposClassNames.insert(composeImplName);
    for(auto intersectionPlace : composeIntersections)
      inputCodeInfo.composIntersection.insert(intersectionPlace);
  }
  
  inputCodeInfo.mainClassNames[inputCodeInfo.mainClassName] = 0; // put main (derived) class name in this hash-set, use 'mainClassNames' instead of 'mainClassName' later
  
  // merge mainClassNames and composClassNames in single array, add 'const Type' names to it; TODO: merge to single function
  {
    inputCodeInfo.dataClassNames.clear();
    //inputCodeInfo.dataClassNames.insert(inputCodeInfo.mainClassNames.begin(),   inputCodeInfo.mainClassNames.end());
    for(auto c : inputCodeInfo.mainClassNames)
      inputCodeInfo.dataClassNames.insert(c.first);
    inputCodeInfo.dataClassNames.insert(myComposClassNames.begin(), myComposClassNames.end());
    inputCodeInfo.dataClassNames.insert("ISceneObject");  // TODO: list all base classes for compose classes 
    inputCodeInfo.dataClassNames.insert("ISceneObject2"); // TODO: list all base classes for compose classes 
    
    std::vector<std::string> constVarianst; 
    constVarianst.reserve(inputCodeInfo.dataClassNames.size());
    for(auto name : inputCodeInfo.dataClassNames) {
      constVarianst.push_back(name + "*");
      constVarianst.push_back(name + " *");
      constVarianst.push_back(name + "&");
      constVarianst.push_back(name + " &");
      constVarianst.push_back(std::string("const ") + name);
      constVarianst.push_back(std::string("const ") + name + "*");
      constVarianst.push_back(std::string("const ") + name + " *");
      constVarianst.push_back(std::string("const ") + name + "&");
      constVarianst.push_back(std::string("const ") + name + " &");
    }
    for(auto name : constVarianst)
      inputCodeInfo.dataClassNames.insert(name);
  }

  inputCodeInfo.mainClassFileInclude = firstPassData.rv.MAIN_FILE_INCLUDE;
  inputCodeInfo.mainClassASTNode     = firstPassData.rv.mci.astNode;
  inputCodeInfo.allKernels           = firstPassData.rv.mci.funKernels;
  inputCodeInfo.allDataMembers       = firstPassData.rv.mci.dataMembers;
  inputCodeInfo.ctors                = firstPassData.rv.mci.ctors;
  inputCodeInfo.allMemberFunctions   = firstPassData.rv.mci.funMembers;
  for(const auto& kv : firstPassData.rv.mci.m_setters)
    std::cout << "[kslicer]: warning, setter '" << kv.first << "' ([[kslicer::setter]]) is deprecated and will be removed" << std::endl;
  inputCodeInfo.ProcessAllSetters(firstPassData.rv.mci.m_setters, compiler);
  kslicer::ProcessGraphicsPipelines(inputCodeInfo, compiler); // render targets of LiteRS::Pipeline members

  std::vector<kslicer::DeclInClass> generalDecls = firstPassData.rv.GetExtractedDecls();
  //debugPrintToFile(generalDecls, "zud_after_extracted.txt");
  if(inputCodeInfo.mainClassASTNode == nullptr)
  {
    std::cout << "[main]: ERROR, main class " << mainClassName.c_str() << " not found" << std::endl;
    return 1;
  }

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  std::cout << "(2) Process control functions; extract local variables, known calls like memcpy, sort, std::fill and other " << std::endl;
  std::cout << "{" << std::endl;

  size_t mainFuncId     = 0;
  bool   graphicsErrors = false;
  for(const auto f : cfList)
  {
    // init control function struct
    //
    auto& mainFuncRef = inputCodeInfo.mainFunc[mainFuncId];
    mainFuncRef.Name  = f.first;
    mainFuncRef.Node  = firstPassData.rv.mci.funControls[mainFuncRef.Name].astNode;

    // Now process each main function: variables and kernel calls, if()->break and if()->return statements.
    //
    {
      auto allMatchers = inputCodeInfo.ListMatchers_CF(mainFuncRef.Name);
      auto pMatcherPrc = inputCodeInfo.MatcherHandler_CF(mainFuncRef, compiler);

      clang::ast_matchers::MatchFinder finder;
      for(auto& matcher : allMatchers)
        finder.addMatcher(clang::ast_matchers::traverse(clang::TK_IgnoreUnlessSpelledInSource,matcher), pMatcherPrc.get());

      std::cout << "  process control function: " << mainFuncRef.Name.c_str() << "(...)" << std::endl;
      auto res = Tool.run(clang::tooling::newFrontendActionFactory(&finder).get());
      std::cout << "  process control function: " << mainFuncRef.Name.c_str() << "(...) --> " << GetClangToolingErrorCodeMessage(res) << std::endl;
      if(!kslicer::ProcessGraphicsCommands(mainFuncRef, inputCodeInfo, compiler)) // LiteRS commands mark vertex and pixel shaders as used kernels
        graphicsErrors = true;

      // filter out unused kernels
      //
      inputCodeInfo.kernels.reserve(inputCodeInfo.allKernels.size());
      inputCodeInfo.kernels.clear();
      for (auto& k : inputCodeInfo.allKernels)
      {
        if(k.second.usedInMainFunc && inputCodeInfo.kernels.find(k.first) == inputCodeInfo.kernels.end())
          inputCodeInfo.kernels[k.first] = k.second;
      }

      // filter out excluded local variables
      //
      for(const auto& var : mainFuncRef.ExcludeList)
      {
        auto ex = mainFuncRef.Locals.find(var);
        if(ex != mainFuncRef.Locals.end())
          mainFuncRef.Locals.erase(ex);
      }

      // process local containers
      //
      mainFuncRef.localContainers.clear();
      for(const auto& v : mainFuncRef.Locals)
        if(v.second.isContainer && v.second.kind == kslicer::DATA_KIND::KIND_VECTOR)
          mainFuncRef.localContainers[v.second.name] = v.second;

      if(mainFuncRef.localContainers.size() != 0)
        inputCodeInfo.hasLocalContainers = true;
    }

    mainFuncId++;
  }

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  if(graphicsErrors) // invalid LiteRS commands can't be rewritten
  {
    std::cout << "[main]: ERROR, invalid graphics commands, " << kslicer::GetErrorCount() << " error(s)" << std::endl;
    return 1;
  }

  std::cout << "(3) Mark data members, methods and functions which are actually used in kernels." << std::endl;
  std::cout << "{" << std::endl;

  // IPV kernel with several top level loops is split to several kernels ('parts'): one part for each parallel loop;
  // single-threaded code between loops becomes init pass of the next part; variables declared there are placed to UBO
  {
    std::vector<kslicer::KernelInfo> newParts;
    for(auto& nk : inputCodeInfo.kernels)
    {
      auto& kernel = nk.second;
      const clang::FunctionDecl* pDef = nullptr;
      if(kernel.pattern != kslicer::PATTERN_TP::PATTERN_IPV || kernel.astNode == nullptr || !kernel.astNode->hasBody(pDef))
        continue;
      auto pBody = clang::dyn_cast<clang::CompoundStmt>(pDef->getBody());
      if(pBody == nullptr)
        continue;
      std::vector<const clang::ForStmt*> loops;
      for(const clang::Stmt* stmt : pBody->body())
        if(auto pFor = clang::dyn_cast<clang::ForStmt>(stmt))
          loops.push_back(pFor);
      if(loops.size() < 2)
        continue;

      std::cout << "  kernel " << kernel.name.c_str() << " has " << loops.size() << " top level loops, it is split to " << loops.size() << " kernels" << std::endl;
      kernel.partsNum      = uint32_t(loops.size());
      kernel.partIndex     = 0;
      kernel.partLoopRange = loops[0]->getSourceRange();
      kernel.partNames.clear();
      for(uint32_t i=1; i<uint32_t(loops.size()); i++)
      {
        kslicer::KernelInfo part = kernel;
        part.funcName      = kernel.name;
        part.name          = kernel.name + "_Part" + std::to_string(i);
        part.partIndex     = i;
        part.partLoopRange = loops[i]->getSourceRange();
        part.partNames.clear();
        kernel.partNames.push_back(part.name);
        newParts.push_back(part);
      }
    }
    for(const auto& part : newParts)
      inputCodeInfo.kernels[part.name] = part;
  }
  
  for(auto& nk : inputCodeInfo.kernels)
  {
    auto& kernel            = nk.second;
    kernel.warpSize         = warpSize;
    kernel.enableSubGroups  = enableSubGroupOps;
    kernel.singleThreadISPC = (ispcThreadModel == 1);
    kernel.openMpAndISPC    = (ispcThreadModel == 2);
    kernel.explicitIdISPC   = ispcExplicitIndices;

    auto kernelMatchers = inputCodeInfo.ListMatchers_KF(kernel);
    auto pFilter        = inputCodeInfo.MatcherHandler_KF(kernel, compiler);

    clang::ast_matchers::MatchFinder finder;
    for(auto& matcher : kernelMatchers)
      finder.addMatcher(clang::ast_matchers::traverse(clang::TK_IgnoreUnlessSpelledInSource, matcher), pFilter.get());

    auto res = Tool.run(clang::tooling::newFrontendActionFactory(&finder).get());
    std::cout << "  process " << kernel.name.c_str() << ":\t" << GetClangToolingErrorCodeMessage(res) << std::endl;

    for(auto& arg : kernel.args) // it is important to run this loop after second stage at which kernel matchers are applied!
      inputCodeInfo.ProcessKernelArg(arg, kernel);
    if(kernel.gpStage != kslicer::GP_STAGE::NONE)
      kslicer::PrepareGraphicsKernel(kernel);

    kernel.isIndirect = inputCodeInfo.IsIndirect(kernel);
    if(kernel.isIndirect)
    {
      kernel.indirectBlockOffset = inputCodeInfo.m_indirectBufferSize;
      inputCodeInfo.m_indirectBufferSize++;
    }

    inputCodeInfo.VisitAndPrepare_KF(kernel, compiler);
    if(kernel.name.find("kernelBE") != std::string::npos)
      inputCodeInfo.ProcessBlockExpansionKernel(kernel, compiler);

    if(kernel.hasFinishPass) // add additional buffers for reduction
    {
      uint32_t buffNumber = 0;
      kslicer::umap<std::string, std::vector<std::string> > arrayBuffers; // array name => one buffer for each array element
      for(auto& redVar : kernel.subjectedToReduction)
      {
        if(inputCodeInfo.pShaderCC->SupportAtomicGlobal(redVar.second))
          continue;

        if(redVar.second.leftIsArray) // any access to array ('m_arr[0]', 'm_arr[i]', ...) reduces all its elements
        {
          auto p = arrayBuffers.find(redVar.second.arrayName);
          if(p == arrayBuffers.end())
          {
            std::vector<std::string> names(redVar.second.arraySize);
            for(auto& name : names)
            {
              std::stringstream strOut;
              strOut << "tmpred" << buffNumber << redVar.second.GetSizeOfDataType();
              inputCodeInfo.AddTempBufferToKernel(strOut.str(), redVar.second.dataType, kernel);
              name = strOut.str();
              buffNumber++;
            }
            p = arrayBuffers.insert({redVar.second.arrayName, names}).first;
          }
          redVar.second.arrayTmpBufferNames = p->second;
          continue;
        }

        std::stringstream strOut;
        strOut << "tmpred" << buffNumber << redVar.second.GetSizeOfDataType();
        inputCodeInfo.AddTempBufferToKernel(strOut.str(), redVar.second.dataType, kernel);
        redVar.second.tmpVarName = strOut.str();
        buffNumber++;
      }
    }
  }

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  std::cout << "(4) Extract functions, constants and structs from 'MainClass' " << std::endl;
  std::cout << "{" << std::endl;

  std::vector<kslicer::FuncData> usedFunctions = kslicer::ExtractUsedFunctions(inputCodeInfo, compiler); // recursive processing of functions used by kernel, extracting all needed functions
  kslicer::AddGraphicsShadersAsMemberFunctions(inputCodeInfo);
  //debugPrintToFile(usedFunctions, "zuf_after_extract.txt");
  
  std::vector<kslicer::DeclInClass> usedDecls;
  for(auto name : inputCodeInfo.mainClassNames)
  {
    auto astNode = inputCodeInfo.allASTNodes.find(name.first);
    if(astNode != inputCodeInfo.allASTNodes.end())
    {
      auto declsPerClass = kslicer::ExtractTCFromClass(name.first, astNode->second, compiler, Tool);
      usedDecls.insert(usedDecls.end(), declsPerClass.begin(), declsPerClass.end());
    }
  }

  for(const auto& usedDecl : usedDecls) // merge usedDecls with generalDecls
  {
    bool found = false;
    for(auto& currDecl : generalDecls)
    {
      if(currDecl.name == usedDecl.name)
      {
        found = true;
        currDecl.inClass = true;
        break;
      }
    }
    if(!found)
      generalDecls.push_back(usedDecl);
  }

  // process virtual functions
  // 
  std::cout << "  (4.0) Process Virtual-Functions-Hierarchies:" << std::endl;
  kslicer::umap<const clang::FunctionDecl*, kslicer::FuncData> procesedFunctions;
  for(auto f  : usedFunctions)
    procesedFunctions[f.astNode] = f;
  
  size_t oldSizeOfFunctions = usedFunctions.size();

  for(auto& k : inputCodeInfo.kernels)
  {
    bool hasVirtual = false;
    for(const auto& f : k.second.usedMemberFunctions) {
      if(f.second.isVirtual) {
        hasVirtual = true;
        break;
      }
    }
    
    if(hasVirtual)
    {
      inputCodeInfo.ProcessVFH(firstPassData.rv.m_classList, compiler);
      inputCodeInfo.ExtractVFHConstants(compiler, Tool);
      
      auto sortedFunctions = kslicer::ExtractUsedFromVFH(inputCodeInfo, compiler, k.second.usedMemberFunctions);
      for(auto f : sortedFunctions) 
      {
        if(f.isMember)
          continue;
        
        if(procesedFunctions.find(f.astNode) == procesedFunctions.end()) 
        {
          procesedFunctions[f.astNode] = f;
          usedFunctions.push_back(f);
        }
      }
  
      inputCodeInfo.VisitAndPrepare_KF(k.second, compiler); // move data from usedContainersProbably to usedContainers if a kernel actually uses it
  
      std::cout << std::endl;
    }
  }

  if(usedFunctions.size() != oldSizeOfFunctions)
    std::stable_sort(usedFunctions.begin(), usedFunctions.end(), [](const auto& a, const auto& b) { return a.depthUse > b.depthUse; });

  std::vector<std::string> usedDefines = kslicer::ExtractDefines(compiler);
  //for(auto def : defines) 
  //  usedDefines.push_back(std::string("#define ") + def.first + " " + def.second);

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  inputCodeInfo.AddSpecVars_CF(inputCodeInfo.mainFunc, inputCodeInfo.kernels);

  if(inputCodeInfo.pShaderCC->MemberFunctionsAreSupported()) // We don't implement this for OpenCL kernels yet ... or at all.
  {
    std::cout << "(4.1) Process Member function calls, extract data accesed in member functions " << std::endl;
    std::cout << "{" << std::endl;
    for(auto& k : inputCodeInfo.kernels)
    {
      std::vector<kslicer::FuncData> usedFunctionsCopy;
      for(auto memberF : k.second.usedMemberFunctions)                    // (1) process member functions
        usedFunctionsCopy.push_back(memberF.second);                                                                                                                           
      usedFunctionsCopy.push_back(kslicer::FuncDataFromKernel(k.second)); // (2) process kernel in the same way as used member functions by this kernel  
      
      clang::Rewriter rewrite2;
      rewrite2.setSourceMgr(compiler.getSourceManager(), compiler.getLangOpts());
    
      auto pInfoVisitor = std::make_shared<kslicer::KernelInfoVisitor>(rewrite2, compiler, &inputCodeInfo, k.second, true);

      for(const auto& f : usedFunctionsCopy)
      {
        if(!f.isMember) // and if is called from this kernel.It it is called, list all input parameters for each call!
          continue;

        // get shader features and other from used member function
        //
        pInfoVisitor->TraverseDecl(const_cast<clang::FunctionDecl*>(f.astNode));

        // list all input parameters for each call of member function inside kernel; in this way we know which textures, vectors and samplers were actually used by these functions
        //
        kslicer::umap<std::string, kslicer::UsedContainerInfo> auxContainers;
        auto machedParams = kslicer::ArgMatchTraversal    (&k.second, f, usedFunctions, inputCodeInfo, compiler);
        auto usedMembers  = kslicer::ExtractUsedMemberData(&k.second, f, usedFunctions, auxContainers, inputCodeInfo, compiler);

        // TODO: process bindedParams correctly
        //
        std::vector<kslicer::DataMemberInfo> samplerMembers;
        for(auto x : usedMembers)
        {
          if(kslicer::IsSamplerTypeName(x.second.type))
          {
            auto y = x.second;
            y.kind = kslicer::DATA_KIND::KIND_SAMPLER;
            samplerMembers.push_back(y);
          }
        }

        for(auto& member : usedMembers)
        {
          k.second.usedMembers.insert(member.first);
          member.second.usedInKernel = true;
          if(kslicer::IsSamplerTypeName(member.second.type)) // actually this is not correct!!!
          {
            for(auto sampler : samplerMembers)
            {
              for(auto map : machedParams)
              {
                for(auto par : map)
                {
                  std::string actualTextureName = par.second;
                  k.second.texAccessSampler[actualTextureName] = sampler.name;
                }
              }
            }
          }
          else if(member.second.isContainer)
          {
            kslicer::UsedContainerInfo info;
            info.type          = member.second.type;
            info.name          = member.second.name;
            info.kind          = member.second.kind;
            info.isConst       = member.second.IsUsedTexture();      // strange thing ...
            k.second.usedContainers[info.name] = info;
          }
          else
          {
            auto p1 = inputCodeInfo.allDataMembers.find(member.first);
            auto p2 = inputCodeInfo.m_setterVars.find(member.first);
            if(p1 != inputCodeInfo.allDataMembers.end())
              p1->second.usedInKernel = true;
            else if(p2 ==  inputCodeInfo.m_setterVars.end()) // don't add setters
              inputCodeInfo.allDataMembers[member.first] = member.second;
          }
        } // end for(auto& member : usedMembers)

        for(const auto& c : auxContainers)
          k.second.usedContainers[c.first] = c.second;
        
      } // end for(const auto& f : usedFunctions)
    } // end for(auto& k : inputCodeInfo.kernels)

    for(auto& k : inputCodeInfo.kernels) 
    {
      // fix "usedInKernel" flag for members that were used in member functions but not in kernels directly
      //
      for(const auto& c : k.second.usedContainers)
      {
        auto pFound = inputCodeInfo.allDataMembers.find(c.second.name);
        if(pFound != inputCodeInfo.allDataMembers.end())
          pFound->second.usedInKernel = true;
      }
      
      // set bind mode (explicit with descriptor set or impleceit with buffer reference)
      //
      for(auto& c : k.second.usedContainers)
      {
        auto pNoBufferReference  = inputCodeInfo.withoutBufferReference.find(c.second.name);
        auto pYesBufferReference = inputCodeInfo.withBufferReference.find(c.second.name);
        if(pNoBufferReference != inputCodeInfo.withoutBufferReference.end())
          c.second.bindWithRef = false;
        else if((pYesBufferReference != inputCodeInfo.withBufferReference.end() || inputCodeInfo.withBufferReferenceAll))
          c.second.bindWithRef = true;

        if(c.second.kind != kslicer::DATA_KIND::KIND_VECTOR || inputCodeInfo.pShaderCC->IsCUDA()) // CUDA: vectors are device pointers anyway
          c.second.bindWithRef = false;

        auto pFound = inputCodeInfo.allDataMembers.find(c.second.name);
        if(pFound != inputCodeInfo.allDataMembers.end())
          pFound->second.bindWithRef = c.second.bindWithRef; 
      }
    }

    std::cout << "}" << std::endl;
    std::cout << std::endl;
  }

  std::cout << "(5) Process control functions to generate all 'MainCmd' functions" << std::endl;
  std::cout << "{" << std::endl;

  // (5) Process controll functions and generate some intermediate cpp code with Vulkan calls
  //
  ObtainKernelsDecl(inputCodeInfo.kernels, compiler, inputCodeInfo.mainClassName, inputCodeInfo);

  inputCodeInfo.allDescriptorSetsInfo.clear();
  /////////////////////////////////////////////////////////////////////////////////////////////// fakeOffset flag for local variables
  if(inputCodeInfo.megakernelRTV)
  {
    inputCodeInfo.megakernelRTV     = false;
    inputCodeInfo.megakernelPrePass = true;

    auto auxDecriptorSets = inputCodeInfo.allDescriptorSetsInfo;
    for(auto& mainFunc : inputCodeInfo.mainFunc)
    {
      if(mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
      {
        std::cout << "  process CF as megakernel " << mainFunc.Name.c_str() << std::endl;
        inputCodeInfo.VisitAndRewrite_CF(mainFunc, compiler);           // ==> output to mainFunc and inputCodeInfo.allDescriptorSetsInfo
      }
    }

    inputCodeInfo.PlugSpecVarsInCalls_CF(inputCodeInfo.mainFunc, inputCodeInfo.kernels, inputCodeInfo.allDescriptorSetsInfo);
    for(const auto& call : inputCodeInfo.allDescriptorSetsInfo)
      inputCodeInfo.ProcessCallArs_KF(call);

    auxDecriptorSets = inputCodeInfo.allDescriptorSetsInfo;
    inputCodeInfo.allDescriptorSetsInfo.clear();

    // analize inputCodeInfo.allDescriptorSetsInfo to mark all args of each kernel that we need to apply fakeOffset(tid) inside kernel to this arg
    //
    for(const auto& call : auxDecriptorSets)
      inputCodeInfo.ProcessCallArs_KF(call);

    inputCodeInfo.megakernelRTV     = true;
    inputCodeInfo.megakernelPrePass = false;
  }
  
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  inputCodeInfo.allDescriptorSetsInfo.clear();          // clear (1)
  if(inputCodeInfo.m_timestampPoolSize != uint32_t(-1)) // clear (2)
    inputCodeInfo.m_timestampPoolSize = 0;
  for(auto& mainFunc : inputCodeInfo.mainFunc)
  {
    std::cout << "  process " << mainFunc.Name.c_str() << std::endl;
    inputCodeInfo.VisitAndRewrite_CF(mainFunc, compiler);  // ==> output to mainFunc and inputCodeInfo.allDescriptorSetsInfo
  }
  inputCodeInfo.PlugSpecVarsInCalls_CF(inputCodeInfo.mainFunc, inputCodeInfo.kernels, inputCodeInfo.allDescriptorSetsInfo);
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  /////////////////////////////////////////////////////////////////////////////////////////////// fakeOffset flag for local variables

  // analize inputCodeInfo.allDescriptorSetsInfo to mark all args of each kernel that we need to apply fakeOffset(tid) inside kernel to this arg
  //
  for(const auto& call : inputCodeInfo.allDescriptorSetsInfo)
    inputCodeInfo.ProcessCallArs_KF(call);

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  std::cout << "(6) Calc offsets for all class members; ingore unused members that were not marked on previous step" << std::endl;
  std::cout << "{" << std::endl;

  kslicer::uset<std::string> forceUsedInKernel;
  //{
  //  if(foundIntersectionShader.accObjName != "")
  //    forceUsedInKernel.insert(foundIntersectionShader.accObjName);
  //}

  for(const auto& k : inputCodeInfo.kernels) // local variables of kernels which are declared before the loop
  {
    for(const auto& var : k.second.localVarsInUBO)
    {
      kslicer::DataMemberInfo member;
      member.name         = var.uboName;
      member.type         = var.typeName;
      member.sizeInBytes  = var.sizeInBytes;
      member.kind         = kslicer::DATA_KIND::KIND_POD;
      member.usage        = kslicer::DATA_USAGE::USAGE_KERNEL_LOCAL;
      member.usedInKernel = true;
      member.isConst      = false;
      if(!var.isSupported)
      {
        std::cout << "  [kslicer]: ERROR, variable '" << var.name << "' of type '" << member.type << "' in kernel '" << k.first << "' is declared before the loop, but can not be placed to UBO" << std::endl;
        continue;
      }
      auto pExisting = inputCodeInfo.allDataMembers.find(var.uboName);
      if(pExisting != inputCodeInfo.allDataMembers.end() && pExisting->second.usage == kslicer::DATA_USAGE::USAGE_KERNEL_LOCAL) // the same variable from other part of this kernel
        continue;
      if(pExisting != inputCodeInfo.allDataMembers.end())
        std::cout << "  [kslicer]: ERROR, kernel local variable '" << var.uboName << "' has the same name as class data member" << std::endl;
      inputCodeInfo.allDataMembers[var.uboName] = member;
    }
  }

  inputCodeInfo.dataMembers = kslicer::MakeClassDataListAndCalcOffsets(inputCodeInfo.allDataMembers, forceUsedInKernel);
  inputCodeInfo.AppendAllRefsBufferIfNeeded(inputCodeInfo.dataMembers);                       // add abstract to concrete tables
  inputCodeInfo.AppendAccelStructForIntersectionShadersIfNeeded(inputCodeInfo.dataMembers, composeImplName);         // ==> process old style (obsolete) intersection shaders
  inputCodeInfo.AppendAccelStructForIntersectionShadersIfNeeded(inputCodeInfo.dataMembers, foundIntersectionShader); // ==> process new style (simplified) intersection shaders

  inputCodeInfo.ProcessMemberTypes(firstPassData.rv.GetOtherTypeDecls(), compiler.getSourceManager(), generalDecls);                   // ==> generalDecls
  inputCodeInfo.ProcessMemberTypesAligment(inputCodeInfo.dataMembers, firstPassData.rv.GetOtherTypeDecls(), compiler.getASTContext()); // ==> inputCodeInfo.dataMembers
  inputCodeInfo.ProcessHashMaps(compiler.getASTContext());                                                                              // ==> inputCodeInfo.hashMaps
  inputCodeInfo.ProcessNeuralNetworks(compiler.getASTContext());                                                                        // ==> inputCodeInfo.nnLayersOfWeights

  std::sort(inputCodeInfo.dataMembers.begin(), inputCodeInfo.dataMembers.end(), kslicer::DataMemberInfo_ByAligment()); // sort by aligment in GLSL

  auto jsonUBO = kslicer::PrepareUBOJson(inputCodeInfo, inputCodeInfo.dataMembers, compiler, textGenSettings);

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  // if user set custom work group size for kernels via hint file we should apply it befor generating kernels
  //
  uint32_t defaultWgSize[3][3] = {{256, 1, 1}, {32,  8, 1}, {8,   8, 8}};

  auto kernelsOptionsAll = inputOptions["kernels"];
  if(!kernelsOptionsAll.is_object())                   // operator[] below turns null into object and invalidates 'pDefaultOpts'
    kernelsOptionsAll = nlohmann::json::object();
  auto pDefaultOpts = kernelsOptionsAll.find("all");
  if(pDefaultOpts == kernelsOptionsAll.end())
    pDefaultOpts = kernelsOptionsAll.find("default");

  if(pDefaultOpts != kernelsOptionsAll.end() && (*pDefaultOpts)["wgSize"] != nullptr && !emptyConfig)
  {
    defaultWgSize[0][0] = (*pDefaultOpts)["wgSize"][0];
    defaultWgSize[0][1] = (*pDefaultOpts)["wgSize"][1];
    defaultWgSize[0][2] = (*pDefaultOpts)["wgSize"][2];
  }
  else if(kernelsOptionsAll["default1D"] != nullptr && !emptyConfig)
  {
    defaultWgSize[0][0] = kernelsOptionsAll["default1D"]["wgSize"][0];
    defaultWgSize[0][1] = kernelsOptionsAll["default1D"]["wgSize"][1];
    defaultWgSize[0][2] = kernelsOptionsAll["default1D"]["wgSize"][2];
  }

  if(kernelsOptionsAll["default2D"] != nullptr && !emptyConfig)
  {
    defaultWgSize[1][0] = kernelsOptionsAll["default2D"]["wgSize"][0];
    defaultWgSize[1][1] = kernelsOptionsAll["default2D"]["wgSize"][1];
    defaultWgSize[1][2] = kernelsOptionsAll["default2D"]["wgSize"][2];
  }

  if(kernelsOptionsAll["default3D"] != nullptr && !emptyConfig)
  {
    defaultWgSize[2][0] = kernelsOptionsAll["default3D"]["wgSize"][0];
    defaultWgSize[2][1] = kernelsOptionsAll["default3D"]["wgSize"][1];
    defaultWgSize[2][2] = kernelsOptionsAll["default3D"]["wgSize"][2];
  }

  for(auto& nk : inputCodeInfo.kernels)
  {
    auto& kernel   = nk.second;
    if(kernel.be.enabled)
      continue;
    auto kernelDim = kernel.GetDim();
    auto kernelOptionsLocal = kernelsOptionsAll[kernel.name];
    if(kernelOptionsLocal != nullptr && pDefaultOpts != kernelsOptionsAll.end()) // 'all'/'default' override only the keys they have,
    {                                                                            // e.g. a named 'wgSize' is kept if 'all' has no 'wgSize'
      for(auto it = pDefaultOpts->begin(); it != pDefaultOpts->end(); ++it)
        if(!it.value().is_null())                                                // operator[] above may add null keys to 'all'
          kernelOptionsLocal[it.key()] = it.value();
    }

    if(kernelOptionsLocal != nullptr && kernelOptionsLocal["wgSize"] != nullptr)
    {
      kernel.wgSize[0] = kernelOptionsLocal["wgSize"][0];
      kernel.wgSize[1] = kernelOptionsLocal["wgSize"][1];
      kernel.wgSize[2] = kernelOptionsLocal["wgSize"][2];
    }
    else
    {
      kernel.wgSize[0] = defaultWgSize[kernelDim-1][0];
      kernel.wgSize[1] = defaultWgSize[kernelDim-1][1];
      kernel.wgSize[2] = defaultWgSize[kernelDim-1][2];
    }

    if(kernelOptionsLocal != nullptr && kernelOptionsLocal["nonConstantData"] != nullptr)
    {
      auto ncBuffers = kernelOptionsLocal["nonConstantData"];
      for(auto& arg : kernel.args) 
      {
        if(ncBuffers[arg.name] != nullptr)
          arg.isConstant = (ncBuffers[arg.name].get<int>() == 0); // "nonConstantData": {"a_out": 1} -- 'a_out' is written, as in template_rendering.cpp
        else
          arg.isConstant = true;
      }
    }
  }

  auto& megakernelsByName = inputCodeInfo.megakernelsByName;
  if(inputCodeInfo.megakernelRTV) // join all kernels in one for each CF
  {
    for(auto& cf : inputCodeInfo.mainFunc)
    {
      if(cf.pattern != kslicer::PATTERN_TP::PATTERN_RTV)
        continue;

      cf.subkernels = kslicer::extractUsedKernelsByName(cf.UsedKernels, inputCodeInfo.kernels);
      cf.megakernel = kslicer::joinToMegaKernel(cf.subkernels, cf);
      cf.megakernel.isMega = true;
      cf.MegaKernelCall    = kslicer::GetCFMegaKernelCall(cf);

      // apply kernel options to megakernels in the same way
      {
        auto kernelOptionsLocal = kernelsOptionsAll[cf.megakernel.name];
        if(kernelOptionsLocal != nullptr && pDefaultOpts != kernelsOptionsAll.end())
          kernelOptionsLocal = (*pDefaultOpts);
        
        if(kernelOptionsLocal != nullptr && kernelOptionsLocal["nonConstantData"] != nullptr)
        {
          auto ncBuffers = kernelOptionsLocal["nonConstantData"];
          for(auto& arg : cf.megakernel.args) 
          {
            if(ncBuffers[arg.name] != nullptr)
              arg.isConstant = (ncBuffers[arg.name].get<int>() != 0);
            else
              arg.isConstant = true;
          }
        }
      }

      megakernelsByName[cf.megakernel.name] = cf.megakernel;
    }

    ObtainKernelsDecl(megakernelsByName, compiler, inputCodeInfo.mainClassName, inputCodeInfo);
    for(auto& cf : inputCodeInfo.mainFunc)
    {
      if(cf.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
        cf.megakernel.DeclCmd = megakernelsByName[cf.megakernel.name].DeclCmd;
    }
    
    // fix megakernels descriptor sets
    //
    for(auto& dsInfo : inputCodeInfo.allDescriptorSetsInfo)
    {
      auto pKernelInfo = megakernelsByName.find(dsInfo.originKernelName);
      if(pKernelInfo == megakernelsByName.end())
        continue;

      dsInfo.isMega = true;
      kslicer::MainFuncInfo* pCF = nullptr;
      std::string cfName = dsInfo.originKernelName.substr(0, dsInfo.originKernelName.size()-4); // cut of "Mega"
      for(size_t i=0; i<inputCodeInfo.mainFunc.size(); i++)
      {
        if(inputCodeInfo.mainFunc[i].Name == cfName)
          pCF = &inputCodeInfo.mainFunc[i];
      }
      if(pCF == nullptr)
        continue;

      for(const auto& inout : pCF->InOuts)
      {
        kslicer::ArgReferenceOnCall arg;
        if(inout.kind == kslicer::DATA_KIND::KIND_POINTER ||
           inout.kind == kslicer::DATA_KIND::KIND_VECTOR  ||
           inout.kind == kslicer::DATA_KIND::KIND_TEXTURE)
        {
          arg.name = inout.name;
          arg.type = inout.type;
          arg.kind = inout.kind;
          arg.isConst = inout.isConst;
          arg.argType = kslicer::KERN_CALL_ARG_TYPE::ARG_REFERENCE_ARG;
          dsInfo.descriptorSetsInfo.push_back(arg);
        }
      }

      for(const auto& c : pKernelInfo->second.usedContainers)
      {
        kslicer::ArgReferenceOnCall arg;
        arg.name = c.second.name;
        arg.type = c.second.type;
        arg.kind = c.second.kind;
        arg.isConst = c.second.isConst;
        arg.argType = kslicer::KERN_CALL_ARG_TYPE::ARG_REFERENCE_CLASS_VECTOR;
        dsInfo.descriptorSetsInfo.push_back(arg);
      }
    }

    // enable Ray Tracing Pipeline if kernel uses accel atruct and this option is enabled in settings
    //
    for(auto& cf : inputCodeInfo.mainFunc) {
      bool hasAccelStructs = false;
      for(const auto& container : cf.megakernel.usedContainers) {
        if(container.second.isAccelStruct()) {
          hasAccelStructs = true;
          break;
        }
      }
      cf.megakernel.enableRTPipeline = (hasAccelStructs && textGenSettings.enableRayGen) || textGenSettings.enableRayGenForce;
      inputCodeInfo.globalDeviceFeatures.useRTX = inputCodeInfo.globalDeviceFeatures.useRTX || hasAccelStructs || textGenSettings.enableRayGenForce;
    }
  }

  // enable Ray Tracing Pipeline if kernel uses accel atruct and this option is enabled in settings
  //
  for(auto& nk : inputCodeInfo.kernels)
  {
    auto& kernel = nk.second;
    bool hasAccelStructs = false;
    for(const auto& container : kernel.usedContainers) {
      if(container.second.isAccelStruct()) {
        hasAccelStructs = true;
        break;
      }
    }
    kernel.enableRTPipeline = (hasAccelStructs && textGenSettings.enableRayGen) || textGenSettings.enableRayGenForce;
  }
  
  ///////////////////////////////////////////////////////////////////////////// fix code for seperate kernel with RT pipeline
  if(!inputCodeInfo.megakernelRTV && textGenSettings.enableRayGen ) 
  { 
    // save correct info
    //
    auto copy = inputCodeInfo.mainFunc;
    auto tmp  = inputCodeInfo.allDescriptorSetsInfo;
    
    inputCodeInfo.allDescriptorSetsInfo.clear();           // clear(1)
    if(inputCodeInfo.m_timestampPoolSize != uint32_t(-1))  // clear(2)
      inputCodeInfo.m_timestampPoolSize = 0;
  
    for(auto& mainFunc : inputCodeInfo.mainFunc)
    {
      if(inputCodeInfo.megakernelRTV && mainFunc.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
        continue;
  
      std::cout << "  process " << mainFunc.Name.c_str() << std::endl;
      inputCodeInfo.VisitAndRewrite_CF(mainFunc, compiler);           // ==> output to mainFunc and inputCodeInfo.allDescriptorSetsInfo
    }
    
    // restore correct info
    //
    auto copy2 = inputCodeInfo.mainFunc;
    inputCodeInfo.mainFunc = copy;
    inputCodeInfo.allDescriptorSetsInfo = tmp;
     
    // extract fixed text
    //
    for(size_t i=0;i<inputCodeInfo.mainFunc.size();i++) {
      if(inputCodeInfo.megakernelRTV && inputCodeInfo.mainFunc[i].pattern == kslicer::PATTERN_TP::PATTERN_RTV)
        continue;
      inputCodeInfo.mainFunc[i].CodeGenerated = copy2[i].CodeGenerated;
    }
  }
  /////////////////////////////////////////////////////////////////////////////

  
  // apply user exclude lists for kernels
  //
  for(auto& k : inputCodeInfo.kernels) 
  {
    auto p = kernelsOptionsAll.find(k.second.name);
    if((p != kernelsOptionsAll.end() || pDefaultOpts != kernelsOptionsAll.end()) && !emptyConfig)
    {
      auto pOption = (p != kernelsOptionsAll.end()) ? p : pDefaultOpts;
      if(pOption != kernelsOptionsAll.end())
      {
        if((*pOption)["ExcludeFunctions"] != nullptr){
        for(auto excludeFunc : (*pOption)["ExcludeFunctions"].items()) {
          std::string name = excludeFunc.value();
          for(auto p = k.second.usedMemberFunctions.begin(); p!=  k.second.usedMemberFunctions.end(); ++p) {
            if(p->second.name == name) {
              k.second.usedMemberFunctions.erase(p);
              break;
            }
          }
        }}
        
        if((*pOption)["ExcludeData"] != nullptr){
        for(auto excludeData : (*pOption)["ExcludeData"].items()) {
          std::string name = excludeData.value();
          auto p = k.second.usedContainers.find(name);
          if(p != k.second.usedContainers.end())
            k.second.usedContainers.erase(p);
        }}
      }
    }
  }
  
  bool newRawname = false;
  if (params.find("-new_rawname") != params.end())
    newRawname = atoi(params["-new_rawname"].c_str()) != 0;

  const std::string rawname = newRawname ? (std::filesystem::path(allFiles[0]).parent_path() / mainClassName).string() : kslicer::CutOffFileExt(allFiles[0]);

  // CUDA back end: report features it does not support yet instead of failing later in templates (see doc/cuda_plan.md)
  //
  if(inputCodeInfo.pShaderCC->IsCUDA())
  {
    std::string unsupported;
    // counts of draws which read data of the class: they are computed on host if kernels do not change that data, otherwise
    // they are known only on the device (indirect draw)
    const std::string countMember = kslicer::GraphicsCountMemberWrittenByKernels(inputCodeInfo);
    if(countMember != "")
      unsupported = "indirect draw of graphics pipeline (a count of a draw reads member '" + countMember + "' which kernels change)";
    for(const auto& member : inputCodeInfo.dataMembers)
    {
      if(!unsupported.empty())
        break;
      // software ray tracing through composition ("composClasses": BVH2CommonRT, BFRayTrace, ...) is ordinary code of kernels,
      // hardware ray tracing of triangles is OptiX (see templates_cuda/gen_optix.cu)
      const bool composed = inputCodeInfo.composPrefix.find(kslicer::CleanTypeName(member.containerDataType)) != inputCodeInfo.composPrefix.end();
      if(member.kind == kslicer::DATA_KIND::KIND_ACCEL_STRUCT && !composed && member.hasIntersectionShader)
        unsupported = "custom primitives of hardware ray tracing (member '" + member.name + "')";
    }
    if(!unsupported.empty())
    {
      std::cout << "[kslicer]: error, " << unsupported.c_str() << " is not supported by CUDA back end yet" << std::endl;
      return 1;
    }
  }

  auto jsonCPP = PrepareJsonForAllCPP(inputCodeInfo, compiler, inputCodeInfo.mainFunc, generalDecls,
                                      rawname + ToLowerCase(suffix) + ".h", threadsOrder,
                                      composeImplName, jsonUBO, textGenSettings, foundIntersectionShader);
  
  std::cout << std::endl;
  std::cout << "(7) Perform final templated text rendering to generate Vulkan calls" << std::endl;
  std::cout << "{" << std::endl;
  if(!inputCodeInfo.pShaderCC->IsCUDA())
    inputCodeInfo.pHostCC->GenerateHost(rawname + ToLowerCase(suffix), jsonCPP, inputCodeInfo, textGenSettings);
  std::cout << "}" << std::endl;
  std::cout << std::endl;

  std::string shaderCCName2 = inputCodeInfo.pShaderCC->Name();
  std::cout << "(8) Generate " << shaderCCName2.c_str() << " kernels" << std::endl;
  std::cout << "{" << std::endl;
  
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
  if(inputCodeInfo.megakernelRTV) // join all kernels in one for each CF, WE MUST REPEAT THIS HERE BECAUSE OF SHITTY FUNCTIONS ARE PROCESSED DURING 'VisitAndRewrite_KF' for kernels !!!
  {
    for(auto& k : inputCodeInfo.kernels)
      k.second.rewrittenText = inputCodeInfo.VisitAndRewrite_KF(k.second, compiler, k.second.rewrittenInit, k.second.rewrittenFinish);

    for(auto& cf : inputCodeInfo.mainFunc)
    {
      if(cf.pattern != kslicer::PATTERN_TP::PATTERN_RTV)
        continue;

      cf.subkernels = kslicer::extractUsedKernelsByName(cf.UsedKernels, inputCodeInfo.kernels);
      cf.megakernel = kslicer::joinToMegaKernel(cf.subkernels, cf);
      cf.megakernel.rewrittenText = inputCodeInfo.VisitAndRewrite_KF(cf.megakernel, compiler, cf.megakernel.rewrittenInit, cf.megakernel.rewrittenFinish);

      // only here we know the full list of shitty functions (with subkernels)
      // so we should update subkernels and apply transform inside "VisitArraySubscriptExpr_Impl" to kernels in the same way we did for functions
      //
      auto oldKernels = cf.subkernels;
      kslicer::uset<std::string> processed;
      cf.subkernelsData.clear();
      for(const auto& name : cf.UsedKernels)
      {
        for(const auto& shit : cf.megakernel.shittyFunctions)
        {
          if(shit.originalName != name)
            continue;

          auto kernel          = inputCodeInfo.kernels[name];
          kernel.currentShit   = shit; // just pass shit inside kernel rewriter via 'kernel.currentShit'; don't want to break VisitAndRewrite_KF API
          kernel.rewrittenText = inputCodeInfo.VisitAndRewrite_KF(kernel, compiler, kernel.rewrittenInit, kernel.rewrittenFinish);
          cf.subkernelsData.push_back(kernel);
          processed.insert(name);
        }
      }

      // get subkernels were processed and rewritten with "shitty" transforms
      //
      cf.subkernels.clear();
      for(const auto& data : cf.subkernelsData)
        cf.subkernels.push_back(&data);

      // get back subkernels which were not processed
      //
      for(const auto& oldKernelP : oldKernels)
      {
        if(processed.find(oldKernelP->name) == processed.end())
          cf.subkernels.push_back(oldKernelP);
      }

      bool hasAccelStructs = false;
      for(const auto& container : cf.megakernel.usedContainers) {
        if(container.second.isAccelStruct()) {
          hasAccelStructs = true;
          break;
        }
      }
      cf.megakernel.enableRTPipeline = (hasAccelStructs && textGenSettings.enableRayGen) || textGenSettings.enableRayGenForce;
    }
  }
  else
  {
    for(auto& k : inputCodeInfo.kernels)
      k.second.rewrittenText = inputCodeInfo.VisitAndRewrite_KF(k.second, compiler, k.second.rewrittenInit, k.second.rewrittenFinish);
  }
  ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

  auto json = kslicer::PrepareJsonForKernels(inputCodeInfo, usedFunctions, generalDecls, compiler, threadsOrder, jsonUBO, kernelsOptionsAll, usedDefines, textGenSettings);
  json["ConfigDefines"] = std::vector<std::string>(); // 'defines' of config: code of functions is copied to shaders with its '#if' blocks, so shaders need them too
  for(const auto& def : defines)
    if(def.first != "CUDA_MATH" || !isCudaLike) // defined for the whole CUDA build
      json["ConfigDefines"].push_back("#define " + def.first + " " + def.second);
  
  //std::ofstream file(inputCodeInfo.mainClassFileName.parent_path() / "z_debug_kernels.json");
  //file << std::setw(2) << json; //
  //file.close();
  
  if(inputCodeInfo.pShaderCC->IsISPC()) {
    json["Constructors"]        = jsonCPP["Constructors"];
    json["HasCommitDeviceFunc"] = jsonCPP["HasCommitDeviceFunc"];
    json["HasGetTimeFunc"]      = jsonCPP["HasGetTimeFunc"];
    json["ClassVars"]           = jsonCPP["ClassVars"];
    json["ClassVectorVars"]     = jsonCPP["ClassVectorVars"];
    json["VectorMembers"]       = jsonCPP["VectorMembers"];   // composed classes: vectors of the implementation ('HasPrefix')
    json["HasPrefixData"]       = jsonCPP["HasPrefixData"];
    json["PrefixDataName"]      = jsonCPP["PrefixDataName"];
    json["PrefixDataClass"]     = jsonCPP["PrefixDataClass"];
    json["MainFunctions"]       = jsonCPP["MainFunctions"];
    json["MainInclude"]         = jsonCPP["MainInclude"];
    json["AdditionalIncludes"]  = jsonCPP["AdditionalIncludes"]; // '-cpp_include', 'additionaIncludes'
    json["MainRawName"]         = rawname; // 'mainClassFileName' may point to merged '*_temp.cpp' file
    json["DefinesISPC"]         = std::vector<std::string>(); // 'defines' of config: code of functions is copied with its '#if' blocks
    for(const auto& def : defines)
      json["DefinesISPC"].push_back("#define " + def.first + " " + def.second);
  }
  else if(inputCodeInfo.pShaderCC->IsCUDA()) {
    jsonCPP["KernelList"]         = json["Kernels"];
    jsonCPP["LocalFunctions"]     = json["LocalFunctions"];
    jsonCPP["LocalFuncDecls"]     = json["LocalFuncDecls"];
    jsonCPP["AllMemberFunctions"] = json["AllMemberFunctions"];
    jsonCPP["ClassDecls"]         = json["ClassDecls"];   // kernels are compiled without user headers: declarations are copied
    {
      // copies of structs, typedefs, constants and free functions in the order of the source code: methods of structs may call
      // free functions and functions use structs; copies made by kslicer (no location) go last
      //
      struct HeaderItem { clang::SourceLocation loc; nlohmann::json data; size_t order; };
      std::vector<HeaderItem> items;
      for(const auto& decl : json["ClassDecls"])
      {
        nlohmann::json local = decl;
        local["IsFunc"] = false;
        items.push_back({clang::SourceLocation::getFromRawEncoding(decl["SrcLoc"].get<unsigned>()), local, items.size()});
      }
      // virtual functions hierarchies: the interface and its implementations are copied as other structs, with 'virtual'
      //
      kslicer::uset<std::string> copiedTypes;
      for(const auto& decl : json["ClassDecls"])
        copiedTypes.insert(decl["Type"].get<std::string>());
      for(const auto& p : inputCodeInfo.m_vhierarchy)
      {
        std::vector<const clang::CXXRecordDecl*> records = {p.second.interfaceDecl};
        for(const auto& impl : p.second.implementations)
          records.push_back(impl.decl);
        for(const auto* pRecord : records)
        {
          if(pRecord == nullptr || copiedTypes.count(pRecord->getNameAsString()) != 0)
            continue;
          kslicer::DeclInClass decl;
          decl.name     = pRecord->getNameAsString();
          decl.type     = decl.name;
          decl.kind     = kslicer::DECL_IN_CLASS::DECL_STRUCT;
          decl.astNode  = const_cast<clang::CXXRecordDecl*>(pRecord);
          decl.srcRange = pRecord->getSourceRange();
          nlohmann::json local;
          local["Text"]   = inputCodeInfo.pShaderCC->PrintHeaderDecl(decl, compiler, nullptr);
          local["IsFunc"] = false;
          local["IsTdef"] = false;
          items.push_back({pRecord->getSourceRange().getBegin(), local, items.size()});
          copiedTypes.insert(decl.name);
        }
      }
      const auto& funcs = json["LocalFunctions"];
      const auto& locs  = json["LocalFunctionsLoc"];
      for(size_t i = 0; i < funcs.size(); i++)
      {
        nlohmann::json local;
        std::string text = funcs[i].get<std::string>();
        const std::string head = text.substr(0, text.find('('));
        if(head.find("inline") == std::string::npos) // the header is included by several files
          text = "inline " + text;
        local["Text"]   = text;
        local["IsFunc"] = true;
        local["IsTdef"] = false;
        const unsigned raw = (i < locs.size()) ? locs[i].get<unsigned>() : 0u;
        items.push_back({clang::SourceLocation::getFromRawEncoding(raw), local, items.size()});
      }
      const auto& sm = compiler.getSourceManager();
      std::stable_sort(items.begin(), items.end(), [&sm](const HeaderItem& a, const HeaderItem& b)
      {
        if(a.loc.isValid() != b.loc.isValid())
          return a.loc.isValid();
        if(!a.loc.isValid() || a.loc == b.loc)
          return a.order < b.order;
        return sm.isBeforeInTranslationUnit(a.loc, b.loc);
      });
      jsonCPP["HeaderDecls"] = std::vector<nlohmann::json>();
      for(const auto& item : items)
        jsonCPP["HeaderDecls"].push_back(item.data);
    }
    jsonCPP["UserTypeDefs"]       = json["UserTypeDefs"];
    jsonCPP["Includes"]           = json["Includes"];
    jsonCPP["ConfigDefines"]      = std::vector<nlohmann::json>(); // 'defines' of config and macros of user files, before LiteMath.h (HALFFLOAT)
    for(const auto& def : defines)
    {
      if(def.first == "CUDA_MATH" || def.first == "KERNEL_SLICER")
        continue;
      nlohmann::json local;
      local["Name"] = def.first;
      local["Text"] = "#define " + def.first + " " + def.second;
      local["Early"] = true;
      jsonCPP["ConfigDefines"].push_back(local);
    }
    kslicer::uset<std::string> userNames; // LiteMath names which user code declares itself or defines as macros
    for(const auto& def : kslicer::ExtractUserDefinesCUDA(compiler, inputCodeInfo))
    {
      jsonCPP["ConfigDefines"].push_back(def);
      userNames.insert(def["Name"].get<std::string>());
    }
    for(const auto& decl : generalDecls)
      if(!kslicer::IsLiteMathSelfAliasCUDA(decl))
        userNames.insert(decl.name);
    for(const auto& func : usedFunctions)
      userNames.insert(func.name);
    const auto liteMathNames  = kslicer::GetLiteMathNamesCUDA(compiler.getASTContext(), userNames);
    jsonCPP["LiteMathNames"]  = liteMathNames;
    jsonCPP["StdMathNames"]   = kslicer::GetStdMathNamesCUDA(compiler.getASTContext(), liteMathNames);
    jsonCPP["NamespaceAliases"] = kslicer::GetNamespaceAliasesCUDA(compiler.getASTContext());
    jsonCPP["LiteNNHeader"]   = kslicer::GetLiteNNHeaderCUDA(compiler);
    jsonCPP["LiteNNNames"]    = kslicer::GetLiteMathNamesCUDA(compiler.getASTContext(), userNames, "LiteNN");
    jsonCPP["CudaHierarchies"] = kslicer::GetHierarchiesCUDA(compiler, inputCodeInfo);
    inputCodeInfo.pHostCC->GenerateHost(rawname + ToLowerCase(suffix), jsonCPP, inputCodeInfo, textGenSettings);
  }

  inputCodeInfo.pShaderCC->GenerateShaders(json, &inputCodeInfo, textGenSettings); // not used by CUDA backend

  std::cout << "}" << std::endl;
  std::cout << std::endl;

  kslicer::CheckForWarnings(inputCodeInfo);

  std::cout << "(9) Generate host code again for 'ListRequiredDeviceFeatures' " << std::endl;
  std::cout << "{" << std::endl;
  {
    auto jsonCPP = PrepareJsonForAllCPP(inputCodeInfo, compiler, inputCodeInfo.mainFunc, generalDecls,
                                        rawname + ToLowerCase(suffix) + ".h", threadsOrder,
                                        composeImplName, jsonUBO, textGenSettings, foundIntersectionShader);
    
    inputCodeInfo.pHostCC->GenerateHostDevFeatures(rawname + ToLowerCase(suffix), jsonCPP, inputCodeInfo, textGenSettings);
  }
  std::cout << "}" << std::endl << std::endl;
  
  std::string mainFileNameStr = fileName.string();
  
  if(mainFileNameStr.find("_temp.cpp") != std::string::npos)
  {
    std::cout << "(10) Removing tmp file " << mainFileNameStr.c_str() << std::endl;
    std::filesystem::remove(fileName);
  }

  if(kslicer::GetErrorCount() != 0)
  {
    std::cout << "(10) Finished with " << kslicer::GetErrorCount() << " error(s)! " << std::endl;
    return 1;
  }

  std::cout << "(10) Finished! " << std::endl;  

  return 0;
} // 14:56;01;05;2025
