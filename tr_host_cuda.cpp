#include "kslicer.h"
#include "template_rendering.h"
#include "class_gen.h"
#include "graphics_pipeline.h"

#include <filesystem>
#include <set>
#include <tuple>
#include <algorithm>
#include <cctype>

#include "clang/Lex/Preprocessor.h"
#include "clang/Lex/MacroInfo.h"

// CUDA back end writes, for 'test_class.h' and suffix '_Generated' (see templates_cuda/):
//   test_class_generated_cuda.h/.cpp     -- host class, compiled by the host compiler with user headers;
//   test_class_generated_cuda_kernels.h -- copies of structs and the UBO, declarations of launch functions (both compilers);
//   test_class_generated_cuda.cu        -- kernels and launch functions, compiled by nvcc;
//   test_class_generated_cuda_optix.cu  -- kernels which trace rays (OptiX raygen programs), compiled to OptiX IR;
//   kslicer_cuda_rt.h/.cu               -- runtime common for all classes: memory, streams, graphs, events.
//
void kslicer::CudaCodeGen::GenerateHost(std::string fullSuffix, nlohmann::json jsonHost, kslicer::MainClassInfo& a_mainClass, const kslicer::TextGenSettings& a_settings)
{
  const std::string ext = (Name() == "hip") ? ".hip" : ".cu";
  const bool hasCudaSuffix = (fullSuffix.size() >= 5 && fullSuffix.substr(fullSuffix.size() - 5) == "_cuda"); // '-suffix _CUDA'
  const std::filesystem::path basePath = hasCudaSuffix ? fullSuffix : fullSuffix + "_cuda";
  const std::string baseName = basePath.filename().string();

  jsonHost["cuda"]          = (Name() == "hip") ? "hip" : "cuda";
  jsonHost["CudaExt"]       = ext;
  jsonHost["CudaAsync"]     = a_mainClass.cudaAsync; // '-cuda_async 1': streams, '<Func>Cmd(stream, ...)'; default: simple synchronous code
  jsonHost["CubStream"]     = a_mainClass.cudaAsync ? "S(a_stream)" : "0";
  jsonHost["MainClassFile"] = baseName;
  jsonHost["KernelsHeader"] = baseName + "_kernels.h";
  jsonHost["DevNamespace"]  = jsonHost["MainClassName"].get<std::string>() + jsonHost["MainClassSuffix"].get<std::string>() + "_DEV";

  // vertex and pixel shaders of graphics pipeline (LiteRS) are not kernels: they are device functions (AllMemberFunctions)
  // which the generated draws call, see GraphicsCUDAJson
  //
  for(const char* listName : {"KernelList", "Kernels"})
  {
    std::vector<nlohmann::json> kernels;
    for(const auto& kernel : jsonHost[listName])
      if(!(kernel.contains("IsGraphics") && kernel["IsGraphics"].get<bool>()))
        kernels.push_back(kernel);
    jsonHost[listName] = kernels;
  }
  kslicer::AddGraphicsToCUDAJson(jsonHost, a_mainClass); // 'GPDrawsCUDA', 'GPPipelinesCUDA'

  // scan and sort of control functions: launch functions on CUB (see MainFunctionRewriterCUDA::VisitCallExpr)
  //
  jsonHost["CudaServiceCalls"] = std::vector<nlohmann::json>();
  bool hasScanInit = false;
  for(const auto& call : a_mainClass.cudaServiceCalls)
  {
    nlohmann::json callJ;
    callJ["Op"]       = call.op;
    callJ["FuncName"] = call.funcName;
    callJ["DataType"] = call.dataType;
    callJ["CmpArgs"]  = call.cmpArgs;
    callJ["CmpBody"]  = call.cmpBody;
    callJ["HasInit"]  = call.hasInit;
    hasScanInit = hasScanInit || (call.hasInit && call.op == "InclusiveScan");
    jsonHost["CudaServiceCalls"].push_back(callJ);
  }
  jsonHost["HasScanInit"] = hasScanInit;

  // vectors of the class on the host: vectors of the implementation of composition ('m_pImpl_vec') are members of that object
  //
  auto setHostName = [&](nlohmann::json& a_vectors)
  {
    for(auto& vec : a_vectors)
    {
      std::string name = vec["Name"].get<std::string>();
      if(vec.contains("HasPrefix") && vec["HasPrefix"].get<bool>() && jsonHost.contains("PrefixDataName"))
      {
        ReplaceFirst(name, jsonHost["PrefixDataName"].get<std::string>() + "_", "");
        name = "pUnderlyingImpl->" + name;
      }
      vec["HostName"] = name;
    }
  };
  setHostName(jsonHost["VectorMembers"]);
  if(jsonHost.contains("AppendVectors"))
    setHostName(jsonHost["AppendVectors"]);

  // 'std::vector<IShape*>' of objects of a virtual functions hierarchy (level 2): the host copies the objects to the device
  //
  if(!jsonHost.contains("CudaHierarchies"))
    jsonHost["CudaHierarchies"] = std::vector<nlohmann::json>();
  for(auto& vec : jsonHost["VectorMembers"])
  {
    vec["VFHInterface"] = "";
    const std::string type = vec.contains("Type") ? vec["Type"].get<std::string>() : std::string("");
    for(auto& h : jsonHost["CudaHierarchies"])
    {
      if(h["Name"] == vec["DataType"] && type.find('*') != std::string::npos)
      {
        vec["VFHInterface"]    = h["Name"];
        h["HasPointerVector"]  = true;
      }
    }
  }
  for(auto& h : jsonHost["CudaHierarchies"])
    if(!h.contains("HasPointerVector"))
      h["HasPointerVector"] = false;

  // LiteNN: the table of layers is 'std::vector<LiteNN::Layer>' (the name without namespace is unknown to the host class);
  // CUDA uploads it and the weights as they are, kernels read the same row-major layout as the CPU code
  //
  for(auto& vec : jsonHost["VectorMembers"])
  {
    auto pMember = a_mainClass.allDataMembers.find(vec["Name"].get<std::string>());
    if(pMember != a_mainClass.allDataMembers.end() && pMember->second.containerDataType.find("LiteNN::Layer") != std::string::npos)
      vec["DataType"] = "LiteNN::Layer";
  }

  // textures: Image2D members (CUDA arrays with surface and texture objects), ICombinedImageSampler members and vectors of them;
  // 'img.sample(m_sampler, uv)' gets the index of the sampler (CudaRewriter::RewriteSamplerArgument)
  //
  jsonHost["CudaImages"]        = std::vector<nlohmann::json>();
  jsonHost["CudaTextures"]      = std::vector<nlohmann::json>();
  jsonHost["CudaTextureArrays"] = std::vector<nlohmann::json>();
  for(const auto& var : a_mainClass.dataMembers)
  {
    if(!var.isContainer || var.usage != kslicer::DATA_USAGE::USAGE_USER)
      continue;
    nlohmann::json tex;
    tex["Name"]      = var.name;
    tex["HasPrefix"] = var.hasPrefix;
    if(var.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED)
      jsonHost["CudaTextures"].push_back(tex);
    else if(var.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY)
      jsonHost["CudaTextureArrays"].push_back(tex);
    else if(var.IsUsedTexture())
    {
      tex["DataType"] = kslicer::CleanTypeName(var.containerDataType);
      jsonHost["CudaImages"].push_back(tex);
    }
  }
  setHostName(jsonHost["CudaImages"]);
  setHostName(jsonHost["CudaTextures"]);
  setHostName(jsonHost["CudaTextureArrays"]);

  jsonHost["CudaSamplers"] = std::vector<nlohmann::json>();
  for(const auto& name : kslicer::CudaSamplerMembers(a_mainClass))
  {
    nlohmann::json sampler;
    sampler["Name"]      = name;
    sampler["HasPrefix"] = false;
    jsonHost["CudaSamplers"].push_back(sampler);
  }
  setHostName(jsonHost["CudaSamplers"]);
  jsonHost["CudaSamplersNum"] = std::max<size_t>(jsonHost["CudaSamplers"].size(), 1);

  bool hasImageArgs = false;
  for(const auto& func : jsonHost["MainFunctions"])
    for(const auto& arg : func["InOutVarsAll"])
      hasImageArgs = hasImageArgs || (arg.contains("IsTexture") && arg["IsTexture"].get<bool>());
  for(const auto& kernel : jsonHost["Kernels"])
    for(const auto& arg : kernel["OriginalArgs"])
      hasImageArgs = hasImageArgs || (arg["Type"].get<std::string>().find("Image2D<") != std::string::npos);
  jsonHost["HasCudaImages"]   = hasImageArgs || !jsonHost["CudaImages"].empty();
  jsonHost["HasCudaTextures"] = jsonHost["HasCudaImages"].get<bool>() || !jsonHost["CudaTextures"].empty() || !jsonHost["CudaTextureArrays"].empty();

  // RTV kernels (wavefront, '-megakernel 0'): the control function runs on the host for all threads at once, each kernel
  // call is one launch for all of them. Kernels get the numbers of threads instead of thread indices, 'kgen_threadFlags'
  // marks threads which finished (a 'return' or 'break' of the control function after a kernel which returns bool);
  // local variables of the control function which kernels get by pointers (payload) are arrays of all threads, kernels
  // access the element of their thread ('*p' ==> 'p[offset]', CudaCompiler::RTVGetFakeOffsetExpression)
  //
  for(const char* listName : {"KernelList", "Kernels"})
    for(auto& kernel : jsonHost[listName])
      for(auto& arg : kernel["OriginalArgs"])
        if(arg["IsThreadFlags"].get<bool>())
        {
          arg["Type"]      = "uint32_t* __restrict__ ";
          arg["IsPointer"] = true;
        }
  // RTV megakernels ('-megakernel 1'): the control function is one kernel '<Func>Mega' of one thread, the kernels it calls
  // are device functions of one thread ('Subkernels'); its host wrapper is '<Func>Mega(...)', without thread flags
  //
  for(const char* listName : {"KernelList", "Kernels"})
    for(auto& kernel : jsonHost[listName])
      kernel["IsWaveRTV"] = kernel["IsRTV"].get<bool>() && !kernel["IsMega"].get<bool>();
  for(auto& kernel : jsonHost["Kernels"])
  {
    if(!kernel["IsMega"].get<bool>())
      continue;
    std::string decl = kernel["OriginalDecl"].get<std::string>(); // 'Func(args)' of the control function
    const size_t opening = decl.find('(');
    if(opening != std::string::npos)
      kernel["OriginalDecl"] = kernel["OriginalName"].get<std::string>() + decl.substr(opening);
  }
  std::set<std::string> subkernelDecls;
  jsonHost["SubkernelsCUDA"] = std::vector<nlohmann::json>(); // a kernel called by several control functions is written once
  for(const auto& kernel : jsonHost["KernelList"])
  {
    if(!kernel.contains("Subkernels"))
      continue;
    for(const auto& sub : kernel["Subkernels"])
      if(subkernelDecls.insert(sub["Decl"].get<std::string>()).second)
        jsonHost["SubkernelsCUDA"].push_back(sub);
  }

  for(auto& kernel : jsonHost["Kernels"]) // host wrappers of RTV kernels: the control function passes the mask of thread flags
  {
    if(!kernel["IsWaveRTV"].get<bool>())
      continue;
    std::string decl = kernel["OriginalDecl"].get<std::string>();
    const size_t closing = decl.rfind(')');
    if(closing == std::string::npos)
      continue;
    const bool noArgs = decl.find_last_not_of(" \t", closing - 1) == decl.find('(');
    decl.insert(closing, noArgs ? "uint32_t a_tFlagsMask" : ", uint32_t a_tFlagsMask");
    kernel["OriginalDecl"] = decl;
  }
  bool hasRTV = false;
  for(const auto& kernel : jsonHost["KernelList"])
    hasRTV = hasRTV || kernel["IsWaveRTV"].get<bool>();
  for(auto& func : jsonHost["MainFunctions"])
  {
    func["IsWaveCUDA"]     = false;
    func["IsMegaCUDA"]     = false;
    func["MegaCallCUDA"]   = "";
    func["PayloadCUDA"]    = std::vector<nlohmann::json>();
    func["ThreadsNumCUDA"] = "1";
    for(const auto& cf : a_mainClass.mainFunc)
    {
      if(cf.Name != func["Name"].get<std::string>() || cf.pattern != kslicer::PATTERN_TP::PATTERN_RTV)
        continue;
      if(a_mainClass.megakernelRTV) // the body of the control function is one launch of '<Func>Mega' for all threads
      {
        std::string call = cf.MegaKernelCall; // 'FuncMegaCmd(a, b, tid)' of Vulkan
        ReplaceFirst(call, cf.Name + "MegaCmd(", cf.Name + "Mega(");
        while(!call.empty() && (call.back() == ';' || call.back() == ' ' || call.back() == '\n'))
          call.pop_back();
        func["IsMegaCUDA"]   = true;
        func["MegaCallCUDA"] = call;
        continue;
      }
      func["IsWaveCUDA"] = true;
      std::string threadsNum;
      for(const auto& var : cf.InOuts)
        if(var.isThreadId)
          threadsNum += (threadsNum.empty() ? "" : "*") + std::string("size_t(") + var.name + ")";
      func["ThreadsNumCUDA"] = threadsNum.empty() ? std::string("1") : threadsNum;
      for(const auto& var : cf.Locals)
      {
        if(var.second.name == "threadFlags")
          continue;
        nlohmann::json local;
        local["Name"] = var.second.name;
        local["Type"] = kslicer::CleanTypeName(var.second.type);
        func["PayloadCUDA"].push_back(local);
      }
    }
  }
  jsonHost["HasRTVCUDA"] = hasRTV;

  // arguments of launch functions: pointers are passed as 'void*', the kernel gets them with the type of its copies of structs
  //
  // structs passed by value: the host passes its struct as the copy of the struct for kernels (the same layout)
  //
  std::set<std::string> structCopies;
  for(const auto& decl : jsonHost["ClassDecls"])
    if(decl["IsType"].get<bool>())
      structCopies.insert(decl["Type"].get<std::string>());
  const std::string devNamespace = jsonHost["DevNamespace"].get<std::string>();

  auto processArgs = [&](nlohmann::json& a_args)
  {
    for(auto& arg : a_args)
    {
      std::string type = arg["Type"].get<std::string>();
      const bool isPointer = arg["IsPointer"].get<bool>();
      ReplaceFirst(type, "__restrict__", "");
      while(!type.empty() && type.back() == ' ')
        type.pop_back();
      std::string valueType = type;
      ReplaceFirst(valueType, "const ", "");
      const bool isStruct = !isPointer && structCopies.find(valueType) != structCopies.end();
      const bool isImage  = !isPointer && valueType.find("Image2D<") != std::string::npos;
      const std::string name = arg["Name"].get<std::string>();
      if(isImage) // the host passes the handle of the copy of its image (a member or an argument of the control function)
      {
        arg["LaunchType"] = type;
        arg["LaunchArg"]  = name;
        arg["HostArg"]    = "ImageOnDevice(" + name + ")";
      }
      else if(isPointer)
      {
        arg["LaunchType"] = "void*";
        arg["LaunchArg"]  = "(" + type + ")" + name;
        arg["HostArg"]    = "(void*)(" + name + ")";
      }
      else if(isStruct)
      {
        arg["LaunchType"] = "const " + valueType + "&";
        arg["LaunchArg"]  = name;
        arg["HostArg"]    = "*reinterpret_cast<const " + devNamespace + "::" + valueType + "*>(&" + name + ")";
      }
      else
      {
        arg["LaunchType"] = type;
        arg["LaunchArg"]  = name;
        arg["HostArg"]    = name;
      }
    }
  };
  for(auto& kernel : jsonHost["Kernels"])
    processArgs(kernel["OriginalArgs"]);

  // the control function for CPU memory is overriden if it has pointers with sizes (FullImpl) or no pointers at all
  //
  for(auto& func : jsonHost["MainFunctions"])
  {
    bool hasPointers = false;
    for(const auto& arg : func["InOutVarsAll"])
      hasPointers = hasPointers || (arg.contains("IsPointer") && arg["IsPointer"].get<bool>()) || (arg.contains("IsTexture") && arg["IsTexture"].get<bool>());
    func["CudaOverride"] = func["OverrideMe"].get<bool>() || !hasPointers;

    // images of arguments are copied by '<Func>GPU' (CUDA arrays), the CPU version copies only pointers with sizes
    bool hasImages = false;
    for(const auto& arg : func["InOutVarsAll"])
      hasImages = hasImages || (arg.contains("IsTexture") && arg["IsTexture"].get<bool>());
    func["CudaImageArgs"] = hasImages;
    if(func.contains("FullImpl"))
    {
      for(const char* listName : {"InputData", "OutputData"})
      {
        auto& list = func["FullImpl"][listName];
        std::vector<nlohmann::json> pointers;
        for(const auto& var : list)
          if(!(var.contains("IsTexture") && var["IsTexture"].get<bool>()))
            pointers.push_back(var);
        list = pointers;
      }
    }
  }

  // copies of structs in the kernels header are compared with user structs by static_assert in the host code: only
  // the types of data which host and kernels share (others may be declared in files which the host class does not include)
  //
  std::set<std::string> sharedTypes;
  auto addShared = [&](std::string a_type)
  {
    ReplaceFirst(a_type, "__restrict__", "");
    ReplaceFirst(a_type, "const ", "");
    a_type.erase(std::remove(a_type.begin(), a_type.end(), '*'), a_type.end());
    a_type.erase(std::remove(a_type.begin(), a_type.end(), '&'), a_type.end());
    a_type.erase(std::remove(a_type.begin(), a_type.end(), ' '), a_type.end());
    sharedTypes.insert(a_type);
  };
  for(const auto& vec : jsonHost["VectorMembers"])
    addShared(vec["DataType"].get<std::string>());
  for(const auto& kernel : jsonHost["Kernels"])
    for(const auto& arg : kernel["OriginalArgs"])
      addShared(arg["Type"].get<std::string>());
  if(jsonHost.contains("UBO") && jsonHost["UBO"].contains("UBOStructFields"))
    for(const auto& field : jsonHost["UBO"]["UBOStructFields"])
      if(field.contains("Type") && field["Type"].is_string())
        addShared(field["Type"].get<std::string>());

  jsonHost["StructChecks"] = std::vector<nlohmann::json>();
  for(const auto& decl : jsonHost["ClassDecls"])
  {
    if(!decl["IsType"].get<bool>() || !decl.contains("Fields") || sharedTypes.find(decl["Type"].get<std::string>()) == sharedTypes.end())
      continue;
    nlohmann::json check;
    const std::string type = decl["Type"].get<std::string>();
    check["DevType"]  = type;
    check["HostType"] = decl["InClass"].get<bool>() ? jsonHost["MainClassName"].get<std::string>() + "::" + type : type;
    check["Fields"]   = decl["Fields"];
    jsonHost["StructChecks"].push_back(check);
  }

  // hardware ray tracing (OptiX): kernels which use an acceleration structure member (not composed: software ray tracing
  // is ordinary code) are raygen programs of '<base>_optix.cu', compiled to OptiX IR and embedded into the program
  // (apps/kslicer_cuda.cmake), launched by optixLaunch (templates_cuda/gen_optix.cu)
  //
  std::set<std::string> accelNames;
  jsonHost["CudaAccelStructs"] = std::vector<nlohmann::json>();
  for(const auto& member : a_mainClass.dataMembers)
  {
    const bool composed = a_mainClass.composPrefix.find(kslicer::CleanTypeName(member.containerDataType)) != a_mainClass.composPrefix.end();
    if(member.kind != kslicer::DATA_KIND::KIND_ACCEL_STRUCT || composed || accelNames.count(member.name) != 0)
      continue;
    nlohmann::json accel;
    accel["Name"]  = member.name;
    accel["Index"] = accelNames.size();
    jsonHost["CudaAccelStructs"].push_back(accel);
    accelNames.insert(member.name);
  }
  std::set<std::string> optixKernels;
  for(auto& kernel : jsonHost["KernelList"])
  {
    bool isOptix = false;
    if(kernel.contains("RTXNames"))
      for(const auto& name : kernel["RTXNames"])
        isOptix = isOptix || accelNames.count(name.get<std::string>()) != 0;
    kernel["IsOptix"] = isOptix;
    if(!isOptix)
      continue;
    kernel["OptixIndex"] = optixKernels.size(); // its raygen record in the shader binding table
    optixKernels.insert(kernel["Name"].get<std::string>());
    const bool hasReduction = (kernel.contains("SubjToRed") && !kernel["SubjToRed"].empty()) || (kernel.contains("ArrsToRed") && !kernel["ArrsToRed"].empty());
    if(kernel["EnableBlockExpansion"].get<bool>() || kernel["IsIndirect"].get<bool>() || hasReduction || kernel["IsSingleThreaded"].get<bool>())
      std::cout << "[kslicer]: error, CUDA: kernel '" << kernel["Name"].get<std::string>() << "' traces rays with OptiX, which does not support "
                << "block expansion, reductions, indirect dispatch and single thread kernels in it" << std::endl;
    for(auto& arg : kernel["OriginalArgs"]) // fields of launch parameters
    {
      std::string type = arg["Type"].get<std::string>();
      ReplaceFirst(type, "__restrict__", "");
      arg["FieldType"] = type;
    }
  }
  for(auto& kernel : jsonHost["Kernels"])
  {
    kernel["IsOptix"] = false;
    for(const auto& k : jsonHost["KernelList"])
      if(k["IsOptix"].get<bool>() && k["Name"] == kernel["OriginalName"])
      {
        kernel["IsOptix"]    = true;
        kernel["OptixIndex"] = k["OptixIndex"];
      }
  }
  jsonHost["OptixKernelsNum"] = optixKernels.size();
  jsonHost["HasOptix"]       = !optixKernels.empty();
  std::string optixModule = baseName + "_optix_ir"; // the symbol of the embedded OptiX IR (kslicer_add_cuda in apps/kslicer_cuda.cmake)
  for(auto& c : optixModule)
    if(!std::isalnum((unsigned char)c))
      c = '_';
  if(std::isdigit((unsigned char)optixModule[0])) // as string(MAKE_C_IDENTIFIER) of CMake
    optixModule = "_" + optixModule;
  jsonHost["OptixModule"]    = optixModule;
  jsonHost["OptixFile"]      = baseName + "_optix" + ext;

  const std::filesystem::path folder = basePath.parent_path();
  kslicer::ApplyJsonToTemplate("templates_cuda/kslicer_cuda_rt.h",  folder / "kslicer_cuda_rt.h",                jsonHost);
  kslicer::ApplyJsonToTemplate("templates_cuda/kslicer_cuda_rt.cu", folder / ("kslicer_cuda_rt" + ext),         jsonHost);
  if(jsonHost["HasGraphicsCUDA"].get<bool>()) // the software rasterizer of draws (not a template)
    std::filesystem::copy_file("templates_cuda/kslicer_cuda_raster.h", folder / "kslicer_cuda_raster.h", std::filesystem::copy_options::overwrite_existing);
  kslicer::ApplyJsonToTemplate("templates_cuda/gen_kernels.h",      basePath.string() + "_kernels.h",           jsonHost);
  kslicer::ApplyJsonToTemplate("templates_cuda/gen_class.cu",       basePath.string() + ext,                    jsonHost);
  if(jsonHost["HasOptix"].get<bool>())
    kslicer::ApplyJsonToTemplate("templates_cuda/gen_optix.cu",     basePath.string() + "_optix" + ext,         jsonHost);
  else // kslicer_add_cuda compiles '<base>_optix.cu' if it exists: a file of an earlier run (other kmake.json) must not stay
    std::filesystem::remove(basePath.string() + "_optix" + ext);
  const std::string hostFolder = a_mainClass.cudaAsync ? "templates_cuda/" : "templates_cuda/simple/"; // the host class differs
  kslicer::ApplyJsonToTemplate(hostFolder + "gen_host.h",           basePath.string() + ".h",                   jsonHost);
  kslicer::ApplyJsonToTemplate(hostFolder + "gen_host.cpp",         basePath.string() + ".cpp",                 jsonHost);
}

// virtual functions hierarchies (VFH): kernels get copies of the interface and of the implementations with 'virtual', so their
// layout is the layout of the host (with the pointer to the table of virtual functions). Objects are copied from the host and
// that table can not be used on the device: 'p->Func(x)' of kernels calls '<Interface>_Func(p, x)', which goes to the
// implementation by the tag of the object ('m_tag', as in GLSL) with a qualified (not virtual) call. Level 1: a vector of
// objects of the interface type; level 2: a vector of pointers to objects of different size, the host copies the objects
// to one buffer (templates_cuda/gen_host.cpp).
//
nlohmann::json kslicer::GetHierarchiesCUDA(const clang::CompilerInstance& a_compiler, const kslicer::MainClassInfo& a_codeInfo)
{
  clang::PrintingPolicy policy(a_compiler.getLangOpts());
  policy.SuppressTagKeyword = true;
  nlohmann::json result = std::vector<nlohmann::json>();
  for(const auto& p : a_codeInfo.m_vhierarchy)
  {
    const auto& h = p.second;
    if(h.interfaceDecl == nullptr)
      continue;
    nlohmann::json hj;
    hj["Name"]          = h.interfaceName;
    hj["Level"]         = int(h.level);
    hj["ObjBufferName"] = h.objBufferName;
    hj["EmptyImpl"]     = "";
    hj["Impls"]         = std::vector<nlohmann::json>();
    for(const auto& impl : h.implementations)
    {
      nlohmann::json ij;
      ij["ClassName"] = impl.name;
      ij["TagName"]   = impl.tagName;
      ij["TagId"]     = impl.tagId;
      if(impl.isEmpty)
        hj["EmptyImpl"] = impl.name;
      else
        hj["Impls"].push_back(ij);
    }
    hj["AllImpls"] = hj["Impls"];
    if(hj["EmptyImpl"].get<std::string>() != "")
    {
      nlohmann::json ij;
      ij["ClassName"] = hj["EmptyImpl"];
      ij["TagId"]     = 0;
      hj["AllImpls"].push_back(ij);
    }

    bool hasTag = false;
    for(const auto* pField : h.interfaceDecl->fields())
      hasTag = hasTag || (pField->getNameAsString() == "m_tag");
    if(!hasTag)
      std::cout << "  [kslicer]: error, CUDA: interface '" << h.interfaceName.c_str() << "' of virtual functions must have the field 'uint32_t m_tag' (the tag of the object)" << std::endl;

    hj["Funcs"] = std::vector<nlohmann::json>();
    for(const auto& vf : h.virtualFunctions)
    {
      const auto* pMethod = clang::dyn_cast_or_null<clang::CXXMethodDecl>(vf.second.astNode);
      if(pMethod == nullptr)
        continue;
      nlohmann::json fj;
      fj["Name"]    = vf.second.name;
      fj["RetType"] = pMethod->getReturnType().getAsString(policy);
      fj["IsConst"] = pMethod->isConst();
      fj["IsPure"]  = kslicer::IsPureVirtual(pMethod);
      fj["Params"]  = std::vector<nlohmann::json>();
      for(const auto* pParam : pMethod->parameters())
      {
        nlohmann::json pj;
        pj["Type"] = pParam->getType().getAsString(policy);
        pj["Name"] = pParam->getNameAsString();
        fj["Params"].push_back(pj);
      }
      hj["Funcs"].push_back(fj);
    }
    result.push_back(hj);
  }
  return result;
}

// names of namespace 'LiteMath' for using-declarations in the code for nvcc: there they hide CUDA types and functions of the
// global namespace (::float4, ::make_float4, ::min, ...); names which the copied user code declares itself are skipped
//
std::vector<std::string> kslicer::GetLiteMathNamesCUDA(const clang::ASTContext& a_ctx, const kslicer::uset<std::string>& a_userNames, const std::string& a_namespace)
{
  std::set<std::string> names;
  for(const clang::Decl* pDecl : a_ctx.getTranslationUnitDecl()->decls())
  {
    const auto* pNamespace = clang::dyn_cast<clang::NamespaceDecl>(pDecl);
    if(pNamespace == nullptr || pNamespace->getNameAsString() != a_namespace)
      continue;
    for(const clang::Decl* pInner : pNamespace->decls())
    {
      const auto* pNamed = clang::dyn_cast<clang::NamedDecl>(pInner);
      if(pNamed == nullptr || !pNamed->getDeclName().isIdentifier() || pNamed->getName().empty())
        continue;
      if(clang::isa<clang::CXXMethodDecl>(pNamed) || !pNamed->getDeclContext()->isNamespace()) // out of class definitions of methods
        continue;
      if(!clang::isa<clang::FunctionDecl>(pNamed) && !clang::isa<clang::FunctionTemplateDecl>(pNamed) && !clang::isa<clang::TagDecl>(pNamed) &&
         !clang::isa<clang::TypedefNameDecl>(pNamed) && !clang::isa<clang::VarDecl>(pNamed) && !clang::isa<clang::ClassTemplateDecl>(pNamed) &&
         !(clang::isa<clang::UsingDecl>(pNamed) && a_namespace == "LiteMath")) // 'using LiteMath::half;' of LiteNN is not repeated
        continue;
      const std::string name = pNamed->getNameAsString();
      if(a_userNames.find(name) == a_userNames.end())
        names.insert(name);
    }
  }
  return std::vector<std::string>(names.begin(), names.end());
}

// 'namespace lm = LiteMath;' of user code: copied functions and kernels may use 'lm::dot(...)', the namespace of the kernels
// gets the same alias
//
std::vector<std::string> kslicer::GetNamespaceAliasesCUDA(const clang::ASTContext& a_ctx)
{
  std::vector<std::string> aliases;
  std::set<std::string> done;
  const auto& sm = a_ctx.getSourceManager();
  for(const clang::Decl* pDecl : a_ctx.getTranslationUnitDecl()->decls())
  {
    const auto* pAlias = clang::dyn_cast<clang::NamespaceAliasDecl>(pDecl);
    if(pAlias == nullptr || pAlias->getNamespace() == nullptr || sm.isInSystemHeader(pAlias->getLocation()))
      continue;
    const std::string target = pAlias->getNamespace()->getQualifiedNameAsString();
    if(target != "LiteMath" && target != "LiteNN")
      continue;
    const std::string text = "namespace " + pAlias->getNameAsString() + " = " + target + ";";
    if(done.insert(text).second)
      aliases.push_back(text);
  }
  return aliases;
}

// 'using float4 = float4;' (or 'typedef LiteMath::float4 float4;') of user code: copied into the namespace of the kernels it would
// be 'typedef float4 float4;' of CUDA '::float4', so it is not copied and 'using LiteMath::float4;' is kept
//
bool kslicer::IsLiteMathSelfAliasCUDA(const kslicer::DeclInClass& a_decl)
{
  if(a_decl.kind != kslicer::DECL_IN_CLASS::DECL_TYPEDEF)
    return false;
  const auto* pTypedef = clang::dyn_cast_or_null<clang::TypedefNameDecl>(a_decl.astNode);
  const auto* pRecord  = (pTypedef != nullptr) ? pTypedef->getUnderlyingType().getCanonicalType()->getAsRecordDecl() : nullptr;
  if(pRecord == nullptr || pRecord->getNameAsString() != a_decl.name)
    return false;
  const auto* pNamespace = clang::dyn_cast<clang::NamespaceDecl>(pRecord->getDeclContext()->getRedeclContext());
  return pNamespace != nullptr && pNamespace->getNameAsString() == "LiteMath";
}

// header which declares namespace 'LiteNN' ('neural.h' of apps/LiteMathAux, its functions for kernels are '__host__ __device__'),
// "" if user code does not include it; the kernels header includes it by the file name, as user code does
//
std::string kslicer::GetLiteNNHeaderCUDA(const clang::CompilerInstance& a_compiler)
{
  const clang::SourceManager& sm = a_compiler.getSourceManager();
  for(const clang::Decl* pDecl : a_compiler.getASTContext().getTranslationUnitDecl()->decls())
  {
    const auto* pNamespace = clang::dyn_cast<clang::NamespaceDecl>(pDecl);
    if(pNamespace != nullptr && pNamespace->getNameAsString() == "LiteNN")
      return std::filesystem::path(std::string(sm.getFilename(sm.getSpellingLoc(pNamespace->getLocation())))).filename().string();
  }
  return "";
}

// functions of the C/C++ math library for which 'LiteMath' has only vector overloads ('floor(float4)', ...): the using-declaration
// 'using LiteMath::floor;' hides scalar 'floor(float)' in the code for nvcc, so 'using std::floor;' is added for them
//
std::vector<std::string> kslicer::GetStdMathNamesCUDA(const clang::ASTContext& a_ctx, const std::vector<std::string>& a_liteMathNames)
{
  static const std::set<std::string> stdMath = {"abs", "fabs", "floor", "ceil", "round", "trunc", "fmod", "exp", "exp2", "log", "log2", "log10",
                                                "pow", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
                                                "fmin", "fmax", "min", "max", "isnan", "isinf", "isfinite", "copysign"};
  std::set<std::string> hasVector, hasScalar;
  for(const clang::Decl* pDecl : a_ctx.getTranslationUnitDecl()->decls())
  {
    const auto* pNamespace = clang::dyn_cast<clang::NamespaceDecl>(pDecl);
    if(pNamespace == nullptr || pNamespace->getNameAsString() != "LiteMath")
      continue;
    for(const clang::Decl* pInner : pNamespace->decls())
    {
      const auto* pNamed = clang::dyn_cast<clang::NamedDecl>(pInner);
      if(pNamed == nullptr || !pNamed->getDeclName().isIdentifier() || stdMath.find(pNamed->getNameAsString()) == stdMath.end())
        continue;
      const std::string name = pNamed->getNameAsString();
      const auto* pFunc      = clang::dyn_cast<clang::FunctionDecl>(pNamed);
      if(pFunc == nullptr || clang::isa<clang::CXXMethodDecl>(pFunc)) // 'using std::min;', templates: scalar version is already there
        hasScalar.insert(name);
      else if(pFunc->getNumParams() > 0 && pFunc->getParamDecl(0)->getType().getNonReferenceType()->isBuiltinType())
        hasScalar.insert(name);
      else
        hasVector.insert(name);
    }
  }
  std::vector<std::string> res;
  for(const auto& name : a_liteMathNames)
    if(hasVector.find(name) != hasVector.end() && hasScalar.find(name) == hasScalar.end())
      res.push_back(name);
  return res;
}

std::string kslicer::GetControlFuncDeclCUDA(const clang::FunctionDecl* fDecl, clang::CompilerInstance& compiler, bool a_gpuSuffix)
{
  std::string text = fDecl->getNameInfo().getName().getAsString();
  auto posDD = text.find("::");
  if(posDD != std::string::npos)
    text = text.substr(posDD, text.size());
  text += "(";
  for(unsigned i=0;i<fDecl->getNumParams();i++)
  {
    auto pParam = fDecl->getParamDecl(i);
    //const clang::QualType typeOfParam =	pParam->getType();
    //std::string typeStr = typeOfParam.getAsString();
    text += kslicer::GetRangeSourceCode(pParam->getSourceRange(), compiler);
    if(i!=fDecl->getNumParams()-1)
      text += ", ";
  }

  return text + ")";
}

// vector member of the class used in a control function: 'm_vec.data()' --> 'm_vec_dev.data()' (device memory)
//
static std::string VectorMemberName(const clang::Expr* a_expr, const kslicer::MainClassInfo* a_pCodeInfo)
{
  if(a_expr == nullptr)
    return "";
  const auto* pMember = clang::dyn_cast<clang::MemberExpr>(a_expr->IgnoreImpCasts());
  if(pMember == nullptr || !clang::isa<clang::CXXThisExpr>(pMember->getBase()->IgnoreImpCasts()))
    return "";
  const std::string name = pMember->getMemberDecl()->getNameAsString();
  auto pFound = a_pCodeInfo->allDataMembers.find(name);
  if(pFound == a_pCodeInfo->allDataMembers.end() || !pFound->second.isContainer)
    return "";
  return name;
}

// type of elements of a pointer or of 'std::vector<T>::iterator' (also a pointer in TINYSTL) as it is named in the kernels header
//
static std::string DevElemTypeCUDA(clang::QualType a_type, const kslicer::MainClassInfo* a_pCodeInfo, const clang::CompilerInstance& a_compiler)
{
  clang::QualType elemType = a_type.getCanonicalType();
  if(elemType->isPointerType())
    elemType = elemType->getPointeeType();
  elemType = elemType.getUnqualifiedType();
  clang::PrintingPolicy policy(a_compiler.getLangOpts());
  policy.SuppressTagKeyword = true;
  std::string res = elemType.getAsString(policy);
  ReplaceFirst(res, "LiteMath::", "");
  ReplaceFirst(res, a_pCodeInfo->mainClassName + "::", ""); // structs of the class are copied to the namespace of kernels
  return res;
}

static const clang::LambdaExpr* FindLambdaCUDA(const clang::Expr* a_expr)
{
  struct Finder : public clang::RecursiveASTVisitor<Finder>
  {
    const clang::LambdaExpr* pLambda = nullptr;
    bool VisitLambdaExpr(clang::LambdaExpr* e) { if(pLambda == nullptr) pLambda = e; return true; }
  } finder;
  finder.TraverseStmt(const_cast<clang::Expr*>(a_expr));
  return finder.pLambda;
}

static bool IsZeroConstantCUDA(const clang::Expr* a_expr, const clang::ASTContext& a_ctx)
{
  clang::Expr::EvalResult res;
  if(a_expr->isValueDependent() || !a_expr->EvaluateAsRValue(res, a_ctx))
    return false;
  if(res.Val.isInt())
    return res.Val.getInt() == 0;
  if(res.Val.isFloat())
    return res.Val.getFloat().isZero();
  return false;
}

// the same scan or sort is generated once; another comparator for the same type gets its own function
//
static std::string AddCudaServiceCall(kslicer::MainClassInfo* a_pCodeInfo, kslicer::CudaServiceCall a_call)
{
  int sameName = 0;
  for(const auto& call : a_pCodeInfo->cudaServiceCalls)
  {
    if(call.op == a_call.op && call.dataType == a_call.dataType && call.cmpArgs == a_call.cmpArgs && call.cmpBody == a_call.cmpBody && call.hasInit == a_call.hasInit)
      return call.funcName;
    if(call.op == a_call.op && call.dataType == a_call.dataType)
      sameName++;
  }
  std::string typeName = a_call.dataType;
  for(auto& c : typeName)
    if(!std::isalnum(static_cast<unsigned char>(c)))
      c = '_';
  a_call.funcName = a_call.op + "_" + typeName + ((sameName > 0) ? "_" + std::to_string(sameName) : std::string(""));
  a_pCodeInfo->cudaServiceCalls.push_back(a_call);
  return a_call.funcName;
}

bool kslicer::MainFunctionRewriterCUDA::IsWaveRTV() const
{
  return m_pMainFunc != nullptr && m_pMainFunc->pattern == kslicer::PATTERN_TP::PATTERN_RTV && !m_pCodeInfo->megakernelRTV;
}

bool kslicer::MainFunctionRewriterCUDA::IsKernelRTV(const clang::CXXMemberCallExpr* a_call) const
{
  if(a_call->getMethodDecl() == nullptr)
    return false;
  auto pKernel = m_pCodeInfo->kernels.find(a_call->getMethodDecl()->getNameAsString());
  return pKernel != m_pCodeInfo->kernels.end() && pKernel->second.pattern == kslicer::PATTERN_TP::PATTERN_RTV;
}

// a local variable of the RTV control function which is passed to kernels (payload): an array of all threads
//
const clang::VarDecl* kslicer::MainFunctionRewriterCUDA::PayloadVar(const clang::Expr* a_expr) const
{
  auto pRef = clang::dyn_cast<clang::DeclRefExpr>(a_expr->IgnoreParenImpCasts());
  if(pRef == nullptr)
    return nullptr;
  auto pVar = clang::dyn_cast<clang::VarDecl>(pRef->getDecl());
  if(pVar == nullptr || !pVar->hasLocalStorage() || clang::isa<clang::ParmVarDecl>(pVar))
    return nullptr;
  return (m_pMainFunc->Locals.find(pVar->getNameAsString()) != m_pMainFunc->Locals.end()) ? pVar : nullptr;
}

bool kslicer::MainFunctionRewriterCUDA::UsesPayload(const clang::Stmt* a_stmt) const
{
  if(a_stmt == nullptr)
    return false;
  if(auto pExpr = clang::dyn_cast<clang::Expr>(a_stmt); pExpr != nullptr && PayloadVar(pExpr) != nullptr)
    return true;
  for(const clang::Stmt* child : a_stmt->children())
    if(UsesPayload(child))
      return true;
  return false;
}

// the mask of thread flags for a kernel call: the same rules as for Vulkan (MainFunctionRewriterVulkan) and ISPC
//
std::string kslicer::MainFunctionRewriterCUDA::ThreadFlagsOfCall(const clang::CXXMemberCallExpr* a_call) const
{
  const auto& kernel  = m_pCodeInfo->kernels.find(a_call->getMethodDecl()->getNameAsString())->second;
  const auto callHash = kslicer::GetHashOfSourceRange(a_call->getSourceRange());
  const auto p3       = m_pMainFunc->CallsInsideFor.find(callHash);
  const auto p4       = m_pMainFunc->ExitExprIfCall.find(callHash);
  std::string flags   = (p3 != m_pMainFunc->CallsInsideFor.end()) ? "inForFlags" : "outOfForFlags";
  if(kernel.isBoolTyped && p4 == m_pMainFunc->ExitExprIfCall.end())
    flags += "D";
  else if(p3 != m_pMainFunc->CallsInsideFor.end() && p3->second.isNegative)
    flags += "N";
  else if(p3 == m_pMainFunc->CallsInsideFor.end() && p4 != m_pMainFunc->ExitExprIfCall.end() && p4->second.isNegative)
    flags += "N";
  return flags;
}

// RTV: 'float4 a, b;' passed to kernels as '&a' are arrays of all threads, declared at the beginning of '<Func>Body'
//
bool kslicer::MainFunctionRewriterCUDA::VisitDeclStmt(clang::DeclStmt* a_decl)
{
  if(!IsWaveRTV())
    return true;
  for(const clang::Decl* pDecl : a_decl->decls())
  {
    auto pVar = clang::dyn_cast<clang::VarDecl>(pDecl);
    if(pVar == nullptr || m_pMainFunc->Locals.find(pVar->getNameAsString()) == m_pMainFunc->Locals.end())
      return true;
  }
  for(const clang::Decl* pDecl : a_decl->decls())
  {
    auto pVar = clang::dyn_cast<clang::VarDecl>(pDecl);
    if(!pVar->hasInit() || clang::isa<clang::CXXConstructExpr>(pVar->getInit()->IgnoreImplicit()) || m_pCodeInfo->megakernelPrePass)
      continue;
    clang::Expr::EvalResult value; // arrays of payload are filled with zeros by '<Func>Body', so 'uint flags = 0;' is right
    const bool isZero = pVar->getInit()->EvaluateAsRValue(value, m_compiler.getASTContext()) &&
                        ((value.Val.isInt() && value.Val.getInt().isZero()) || (value.Val.isFloat() && value.Val.getFloat().isPosZero()));
    if(!isZero)
      kslicer::PrintError("CUDA: local variable '" + pVar->getNameAsString() + "' of RTV control function is passed to kernels and can not be initialized here: initialize it by a kernel", pVar->getSourceRange(), m_sm);
  }
  const std::string text = kslicer::GetRangeSourceCode(a_decl->getSourceRange(), m_compiler);
  kslicer::ReplaceTextSafe(m_rewriter, a_decl->getSourceRange(), "// " + text + " -- arrays of all threads, see the beginning of the function");
  return true;
}

// RTV: '&a' ==> 'a.data()', the kernel moves the pointer to the element of its thread
//
bool kslicer::MainFunctionRewriterCUDA::VisitUnaryOperator(clang::UnaryOperator* a_op)
{
  if(!IsWaveRTV() || a_op->getOpcode() != clang::UO_AddrOf)
    return true;
  if(auto pVar = PayloadVar(a_op->getSubExpr()))
    kslicer::ReplaceTextSafe(m_rewriter, a_op->getSourceRange(), pVar->getNameAsString() + ".data()");
  return true;
}

// RTV: 'if(!kernel_Step(tid, &x)) break;' ==> 'kernel_Step(tid, x.data(), inForFlagsN);': the kernel sets thread flags,
// other kernels skip finished threads; 'if(isDead(x)) break;' with payload in condition is checked by kernels themselves
//
bool kslicer::MainFunctionRewriterCUDA::VisitIfStmt(clang::IfStmt* a_if)
{
  if(!IsWaveRTV())
    return true;
  const clang::Expr* cond = a_if->getCond()->IgnoreParenImpCasts();
  if(auto pNot = clang::dyn_cast<clang::UnaryOperator>(cond); pNot != nullptr && pNot->getOpcode() == clang::UO_LNot)
    cond = pNot->getSubExpr()->IgnoreParenImpCasts();

  if(auto pCall = clang::dyn_cast<clang::CXXMemberCallExpr>(cond); pCall != nullptr && IsKernelRTV(pCall))
  {
    const std::string callText = m_rewriter.getRewrittenText(pCall->getSourceRange()); // with thread flags
    const bool        braces   = clang::isa<clang::CompoundStmt>(a_if->getThen());     // 'break;' leaves its ';' after the range
    kslicer::ReplaceTextSafe(m_rewriter, a_if->getSourceRange(), callText + (braces ? ";" : ""));
    return true;
  }

  const clang::Stmt* pThen = a_if->getThen();
  if(auto pBlock = clang::dyn_cast<clang::CompoundStmt>(pThen); pBlock != nullptr && pBlock->size() == 1)
    pThen = pBlock->body_front();
  const bool exitStmt = clang::isa<clang::BreakStmt>(pThen) || clang::isa<clang::ReturnStmt>(pThen) || clang::isa<clang::ContinueStmt>(pThen);
  if(exitStmt && a_if->getElse() == nullptr && UsesPayload(a_if->getCond()))
  {
    const std::string text = kslicer::GetRangeSourceCode(a_if->getCond()->getSourceRange(), m_compiler);
    kslicer::ReplaceTextSafe(m_rewriter, a_if->getSourceRange(), "{} // 'if(" + text + ") ...' is checked by kernels for every thread");
  }
  return true;
}

bool kslicer::MainFunctionRewriterCUDA::VisitCXXMemberCallExpr(clang::CXXMemberCallExpr* f)
{
  if(IsWaveRTV() && IsKernelRTV(f)) // RTV kernel: the mask of thread flags is the last argument of its host wrapper
  {
    std::string text = m_rewriter.getRewrittenText(f->getSourceRange());
    const size_t closing = text.rfind(')');
    if(closing != std::string::npos)
    {
      std::string extra;
      bool hasArgs = false;
      for(unsigned i = 0; i < f->getNumArgs(); i++)
      {
        if(auto pDefault = clang::dyn_cast<clang::CXXDefaultArgExpr>(f->getArg(i))) // omitted arguments: before the mask
          extra += ", " + kslicer::GetRangeSourceCode(pDefault->getExpr()->getSourceRange(), m_compiler);
        else
          hasArgs = true;
      }
      extra += ", " + ThreadFlagsOfCall(f);
      auto& kernel = m_pCodeInfo->kernels.find(f->getMethodDecl()->getNameAsString())->second;
      for(unsigned i = 0; i < f->getNumArgs() && i < kernel.args.size(); i++) // '&x' of payload: the kernel moves the pointer to its thread
      {
        auto pAddr = clang::dyn_cast<clang::UnaryOperator>(f->getArg(i)->IgnoreParenImpCasts());
        if(pAddr != nullptr && pAddr->getOpcode() == clang::UO_AddrOf && PayloadVar(pAddr->getSubExpr()) != nullptr)
          kernel.args[i].needFakeOffset = true;
      }
      if(!hasArgs)
        extra = extra.substr(2);
      text.insert(closing, extra);
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), text);
    }
    return true;
  }

  const std::string fname = f->getMethodDecl()->getNameInfo().getName().getAsString();
  if(fname == "clear" && kslicer::IsHashMapType(f->getObjectType())) // std::unordered_map member: the device table is cleared in the stream
  {
    const std::string mapName = kslicer::GetHashMapNameFromExpr(f->getImplicitObjectArgument());
    if(mapName != "")
    {
      const std::string fieldOfUBO = "(char*)m_uboDev + offsetof(" + DevNamespace() + "::UniformBufferObjectData, " + mapName + ")";
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), "kslicer_cuda::ClearHashMap(" + mapName + "_dev, " + fieldOfUBO + StreamArg() + ")");
    }
  }
  else if(fname == "data" || fname == "begin" || fname == "end") // 'm_vec.begin()' as an argument of 'std::sort'
  {
    const std::string memberName = VectorMemberName(f->getImplicitObjectArgument(), m_pCodeInfo);
    if(memberName != "" && fname == "end")
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), "(" + memberName + "_dev.data() + " + memberName + ".size())");
    else if(memberName != "")
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), memberName + "_dev.data()");
  }
  return true;
}

bool kslicer::MainFunctionRewriterCUDA::VisitCallExpr(clang::CallExpr* f)
{
  const FunctionDecl* fDecl = f->getDirectCallee();
  if(fDecl == nullptr || clang::isa<clang::CXXMemberCallExpr>(f))
    return true;

  kslicer::GPCommand gpCommand;
  if(kslicer::ParseGraphicsCommand(f, gpCommand)) // LiteRS::Clear, LiteRS::DrawTriangles, ...: functions of the host class (gen_host.h)
  {
    kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), MakeGraphicsCommandString(f, gpCommand));
    return true;
  }

  const std::string fname = fDecl->getNameInfo().getName().getAsString();
  auto argText = [&](unsigned i) { return m_rewriter.getRewrittenText(f->getArg(i)->getSourceRange()); }; // with 'm_vec_dev.data()' 

  if(fname == "memcpy" && f->getNumArgs() == 3) // pointers of a control function point to device memory
  {
    const std::string text = "kslicer_cuda::CopyDevice(" + argText(0) + ", " + argText(1) + ", " + argText(2) + StreamArg() + ")";
    kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), text);
  }
  else if(fname == "ReduceAddInit" && f->getNumArgs() == 2) // kernels add to the device copy of the vector
  {
    const std::string memberName = VectorMemberName(f->getArg(0), m_pCodeInfo);
    if(memberName != "")
    {
      const std::string text = "kslicer_cuda::Memset(" + memberName + "_dev.data(), 0, " + memberName + "_dev.capacity()*sizeof(" + memberName + "[0])" + StreamArg() + "), size_t(" + argText(1) + ")";
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), "(" + text + ")");
    }
  }
  else if((fname == "exclusive_scan" || fname == "inclusive_scan") && f->getNumArgs() >= 3 && fDecl->isInStdNamespace()) // CUB in the '.cu'
  {
    const bool     exclusive = (fname == "exclusive_scan");
    const unsigned numArgs   = f->getNumArgs();
    const clang::Expr* pInit = nullptr;
    const clang::Expr* pOp   = nullptr;
    if(exclusive) // exclusive_scan(first, last, out, init[, op]), inclusive_scan(first, last, out[, op[, init]])
    {
      pInit = (numArgs >= 4) ? f->getArg(3) : nullptr;
      pOp   = (numArgs >= 5) ? f->getArg(4) : nullptr;
    }
    else
    {
      pOp   = (numArgs >= 4) ? f->getArg(3) : nullptr;
      pInit = (numArgs >= 5) ? f->getArg(4) : nullptr;
    }
    if(pOp != nullptr && pOp->getType().getAsString().find("plus") == std::string::npos)
      kslicer::PrintError("only the sum ('std::plus') is supported in '" + fname + "' for CUDA back end", f->getSourceRange(), m_sm);

    kslicer::CudaServiceCall call;
    call.op       = exclusive ? "ExclusiveScan" : "InclusiveScan";
    call.dataType = DevElemTypeCUDA(f->getArg(2)->getType(), m_pCodeInfo, m_compiler);
    call.hasInit  = (pInit != nullptr) && !IsZeroConstantCUDA(pInit, m_compiler.getASTContext());
    const std::string funcName = AddCudaServiceCall(m_pCodeInfo, call);

    const std::string first = argText(0), last = argText(1);
    std::string text = DevNamespace() + "::" + funcName + "(" + StreamFirstArg() + "(const void*)(" + first + "), size_t((" + last + ") - (" + first + ")), (void*)(" + argText(2) + ")";
    if(call.hasInit)
      text += ", " + m_rewriter.getRewrittenText(pInit->getSourceRange());
    kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), text + ")");
  }
  else if(fname == "sort" && (f->getNumArgs() == 2 || f->getNumArgs() == 3) && fDecl->isInStdNamespace())
  {
    kslicer::CudaServiceCall call;
    call.op       = "Sort";
    call.dataType = DevElemTypeCUDA(f->getArg(0)->getType(), m_pCodeInfo, m_compiler);
    call.cmpArgs  = "const " + call.dataType + "& a, const " + call.dataType + "& b";
    call.cmpBody  = "{ return a < b; }";
    if(f->getNumArgs() == 3)
    {
      const clang::LambdaExpr* pLambda = FindLambdaCUDA(f->getArg(2));
      if(pLambda == nullptr || pLambda->capture_size() != 0)
      {
        kslicer::PrintError("comparator of 'std::sort' must be a lambda without captures for CUDA back end", f->getSourceRange(), m_sm);
        return true;
      }
      const clang::CXXMethodDecl* pOperator = pLambda->getCallOperator();
      call.cmpArgs = "";
      for(unsigned i = 0; i < pOperator->getNumParams(); i++)
        call.cmpArgs += ((i == 0) ? "" : ", ") + kslicer::GetRangeSourceCode(pOperator->getParamDecl(i)->getSourceRange(), m_compiler);
      call.cmpBody = kslicer::GetRangeSourceCode(pLambda->getBody()->getSourceRange(), m_compiler);
    }
    const std::string funcName = AddCudaServiceCall(m_pCodeInfo, call);
    const std::string first = argText(0), last = argText(1);
    const std::string text  = DevNamespace() + "::" + funcName + "(" + StreamFirstArg() + "(void*)(" + first + "), size_t((" + last + ") - (" + first + ")))";
    kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), text);
  }
  else if(fname == "ReduceAddComplete" && f->getNumArgs() == 1)
  {
    if(VectorMemberName(f->getArg(0), m_pCodeInfo) != "")
      kslicer::ReplaceTextSafe(m_rewriter, f->getSourceRange(), "(void)0");
  }

  return true;
}

// 'Clear_<pipeline>()' and '<draw>([indices, ]count[, instCount], args...)' of the host class; the index buffer is the device copy
// of the vector member. Counts which read data of the class (indirect draws of Vulkan) are computed on the device and read
// back first ('ReadDrawCounts'), other counts are computed on the host
//
std::string kslicer::MainFunctionRewriterCUDA::MakeGraphicsCommandString(const clang::CallExpr* a_call, const kslicer::GPCommand& a_cmd)
{
  if(a_cmd.kind == kslicer::GPCommand::KIND::CLEAR)
    return "Clear_" + a_cmd.pipeline + "()";

  const auto& indirectDraws = m_pCodeInfo->graphics.indirectDrawByCall;
  const auto  pIndirect     = indirectDraws.find(kslicer::GraphicsCallKey(m_pMainFunc->Name, a_call, m_sm));
  const bool  indirect      = (pIndirect != indirectDraws.end());
  const size_t countsNum    = std::min<size_t>(a_cmd.instanced ? 2 : 1, a_cmd.countAndArgs.size());
  auto argText = [&](size_t i) { return m_rewriter.getRewrittenText(static_cast<const clang::Expr*>(a_cmd.countAndArgs[i])->getSourceRange()); };

  std::string counts[2] = {"0u", "1u"};
  for(size_t i = 0; i < countsNum; i++)
    counts[i] = "uint32_t(" + argText(i) + ")";

  std::string text = kslicer::GraphicsDrawName(a_cmd) + "(";
  if(a_cmd.indexed)
  {
    text += a_cmd.indexBuffer + "_dev.data()";
    if(a_cmd.indexOffset != nullptr)
      text += " + (" + m_rewriter.getRewrittenText(static_cast<const clang::Expr*>(a_cmd.indexOffset)->getSourceRange()) + ")";
    text += ", ";
  }
  for(size_t i = 0; i < countsNum; i++)
    text += ((i == 0) ? "" : ", ") + (indirect ? "kgenCounts[" + std::to_string(i) + "]" : counts[i]);
  for(size_t i = countsNum; i < a_cmd.countAndArgs.size(); i++) // additional arguments of vertex shader
    text += ", " + argText(i);
  text += ")";
  if(!indirect)
    return text;

  // counts of the host are passed for the counts which do not read data of the class (they may use locals of the control function)
  //
  std::string hostCounts[2] = {"0u", "1u"};
  for(size_t i = 0; i < countsNum; i++)
    if(!kslicer::GraphicsCountReadsClassData(a_cmd.countAndArgs[i]))
      hostCounts[i] = counts[i];
  return "{ uint32_t kgenCounts[2] = {" + hostCounts[0] + ", " + hostCounts[1] + "}; ReadDrawCounts(" + std::to_string(pIndirect->second) +
         "u, kgenCounts); " + text + "; }";
}

// true if 'a_var' is used in arguments of a kernel call of the control function
//
bool kslicer::MainFunctionRewriterCUDA::PassedToKernel(const clang::VarDecl* a_var) const
{
  struct Finder : public clang::RecursiveASTVisitor<Finder>
  {
    const clang::VarDecl* pVar  = nullptr;
    MainClassInfo*        pInfo = nullptr;
    bool                  found = false;
    bool VisitCXXMemberCallExpr(clang::CXXMemberCallExpr* f)
    {
      const clang::CXXMethodDecl* pMethod = f->getMethodDecl();
      if(pMethod == nullptr || !pInfo->IsKernel(pMethod->getNameAsString()))
        return true;
      for(const clang::Expr* pArg : f->arguments())
      {
        struct RefFinder : public clang::RecursiveASTVisitor<RefFinder>
        {
          const clang::VarDecl* pVar = nullptr;
          bool found = false;
          bool VisitDeclRefExpr(clang::DeclRefExpr* e) { found = found || (e->getDecl() == pVar); return true; }
        } refs;
        refs.pVar = pVar;
        refs.TraverseStmt(const_cast<clang::Expr*>(pArg));
        found = found || refs.found;
      }
      return true;
    }
  } finder;
  finder.pVar  = a_var;
  finder.pInfo = m_pCodeInfo;
  if(m_pFunc != nullptr && m_pFunc->hasBody())
    finder.TraverseStmt(m_pFunc->getBody());
  return finder.found;
}

// 'std::vector<T> v(n);' passed to kernels -> device memory of the stream (the temporary buffers of Vulkan)
//
bool kslicer::MainFunctionRewriterCUDA::VisitVarDecl(clang::VarDecl* a_var)
{
  if(!a_var->isLocalVarDecl())
    return true;
  const auto* pRecord = a_var->getType()->getAsCXXRecordDecl();
  const auto* pSpec   = clang::dyn_cast_or_null<clang::ClassTemplateSpecializationDecl>(pRecord);
  if(pSpec == nullptr || pSpec->getQualifiedNameAsString() != "std::vector" || pSpec->getTemplateArgs().size() < 1)
    return true;
  if(!PassedToKernel(a_var))
    return true;

  const auto* pInit = clang::dyn_cast_or_null<clang::CXXConstructExpr>(a_var->getInit());
  if(pInit == nullptr || pInit->getNumArgs() < 1 || clang::isa<clang::CXXDefaultArgExpr>(pInit->getArg(0)) ||
     (pInit->getNumArgs() > 1 && !clang::isa<clang::CXXDefaultArgExpr>(pInit->getArg(1))))
  {
    kslicer::PrintError(std::string("local vector '") + a_var->getNameAsString() + "' passed to kernels must be declared as 'std::vector<T> " +
                        a_var->getNameAsString() + "(size);' for CUDA back end", a_var->getSourceRange(), m_sm);
    return true;
  }

  clang::PrintingPolicy policy(m_compiler.getLangOpts());
  const std::string elemType = pSpec->getTemplateArgs()[0].getAsType().getAsString(policy);
  const std::string sizeText = m_rewriter.getRewrittenText(pInit->getArg(0)->getSourceRange());
  const std::string text     = "kslicer_cuda::local_vector<" + elemType + "> " + a_var->getNameAsString() + "(" + sizeText + StreamArg() + ")";
  kslicer::ReplaceTextSafe(m_rewriter, a_var->getSourceRange(), text);
  return true;
}

// macros of user files (not of folders of 'includeIgnore' and not of TINYSTL) for the kernels header: they may change
// the code of copied declarations or of LiteMath ('#define HALFFLOAT' before '#include "LiteMath.h"')
//
std::vector<nlohmann::json> kslicer::ExtractUserDefinesCUDA(const clang::CompilerInstance& a_compiler, kslicer::MainClassInfo& a_codeInfo)
{
  const clang::SourceManager& sm = a_compiler.getSourceManager();
  const clang::Preprocessor&  pp = a_compiler.getPreprocessor();

  // macros defined before LiteMath (as 'HALFFLOAT') are written before '#include "LiteMath.h"', others after it
  clang::SourceLocation liteMathLoc;
  for(const clang::Decl* pDecl : a_compiler.getASTContext().getTranslationUnitDecl()->decls())
  {
    const auto* pNamespace = clang::dyn_cast<clang::NamespaceDecl>(pDecl);
    if(pNamespace != nullptr && pNamespace->getNameAsString() == "LiteMath")
    {
      liteMathLoc = pNamespace->getBeginLoc();
      break;
    }
  }

  std::vector< std::tuple<clang::SourceLocation, std::string, std::string> > found;
  for(auto macro = pp.macro_begin(); macro != pp.macro_end(); macro++)
  {
    const clang::IdentifierInfo* pId = macro->first;
    if(!pId->hasMacroDefinition() || pId->isPoisoned())
      continue;
    const std::string name = pId->getName().str();
    if(name == "KERNEL_SLICER" || name == "CUDA_MATH" || name.rfind("__", 0) == 0)
      continue;
    const clang::MacroDirective* pMD = pp.getLocalMacroDirective(const_cast<clang::IdentifierInfo*>(pId));
    if(pMD == nullptr || pMD->getMacroInfo() == nullptr)
      continue;
    const clang::MacroInfo* pMI = pMD->getMacroInfo();
    const clang::SourceLocation loc = pMI->getDefinitionLoc();
    if(!loc.isValid())
      continue;
    const std::string fileName = std::string(sm.getFilename(sm.getSpellingLoc(loc)));
    if(fileName.empty() || fileName.find("TINYSTL") != std::string::npos)
      continue;
    if(a_codeInfo.IsInExcludedFolder(fileName) && name != "HALFFLOAT") // 'HALFFLOAT' of library headers ('neural.h') is needed by LiteMath
      continue;

    std::string text = "#define " + name;
    if(pMI->isFunctionLike())
    {
      text += "(";
      bool first = true;
      for(const auto* pParam : pMI->params())
      {
        text += (first ? "" : ", ") + pParam->getName().str();
        first = false;
      }
      text += ")";
    }
    for(const auto& token : pMI->tokens())
      text += (token.hasLeadingSpace() || &token == &pMI->tokens().front() ? " " : "") + pp.getSpelling(token);
    found.push_back(std::make_tuple(loc, name, text));
  }

  std::sort(found.begin(), found.end(), [&sm](const auto& a, const auto& b) { return sm.isBeforeInTranslationUnit(std::get<0>(a), std::get<0>(b)); });

  std::vector<nlohmann::json> result;
  for(const auto& def : found)
  {
    nlohmann::json local;
    local["Name"] = std::get<1>(def);
    local["Text"] = std::get<2>(def);
    local["Early"] = liteMathLoc.isValid() && sm.isBeforeInTranslationUnit(std::get<0>(def), liteMathLoc);
    result.push_back(local);
  }
  return result;
}
