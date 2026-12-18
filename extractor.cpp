#include <unordered_set>
#include "extractor.h"
#include "ast_matchers.h"

#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/AST/ASTTypeTraits.h"
#include "clang/AST/DeclTemplate.h"

#include <vector>
#include <queue>
#include <stack>
#include <algorithm>
#include <tuple>

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static clang::MemberExpr* ExtractVCallDataMemberExpr(clang::Expr *expr, const std::string& a_targetName) 
{
  // Рекурсивно ищем выражение-член, соответствующее a_targetName
  if (clang::MemberExpr *memberExpr = clang::dyn_cast<clang::MemberExpr>(expr)) 
    if (memberExpr->getMemberDecl()->getNameAsString() == a_targetName)
      return memberExpr;

  for (clang::Stmt *child : expr->children()) 
  {
    if (child) 
      if (clang::MemberExpr *result = ExtractVCallDataMemberExpr(clang::dyn_cast<clang::Expr>(child), a_targetName)) 
        return result;
  }

  return nullptr;
}

struct CallClassificationResult 
{
  kslicer::MainClassInfo::VFH_LEVEL level;
  const clang::MemberExpr*          materialsMemberExpr;
  std::string                       vectorType;
  std::string                       vectorName;
  std::string                       containerType;
  std::string                       containerDataType;
};

static CallClassificationResult ClassifVirtualCall(const clang::CallExpr* call) 
{
    CallClassificationResult result = {};

    // Получаем вызываемое выражение (callee) и пропускаем все ImplicitCastExpr
    const clang::Expr* callee = kslicer::RemoveImplicitCast(call->getCallee());

    const auto* memberExpr = clang::dyn_cast<clang::MemberExpr>(callee);
    if(memberExpr == nullptr)
      return result;

    // Проверка на первый тип/уровень вызова, соотвествующий VFH_LEVEL_1: "(m_materials.data() + matId)->GetColor()"
    //
    if (memberExpr) 
    {
      const clang::Expr* baseExpr = kslicer::RemoveImplicitCast(memberExpr->getBase());
      const auto* parenExpr = clang::dyn_cast<clang::ParenExpr>(baseExpr);
      if (parenExpr) {
          const auto* binOp = clang::dyn_cast<clang::BinaryOperator>(kslicer::RemoveImplicitCast(parenExpr->getSubExpr()));
          if (binOp && binOp->getOpcode() == clang::BO_Add) {
              const auto* lhs = clang::dyn_cast<clang::CXXMemberCallExpr>(kslicer::RemoveImplicitCast(binOp->getLHS()));
              if (lhs) {
                  const auto* dataMemberExpr = clang::dyn_cast<clang::MemberExpr>(kslicer::RemoveImplicitCast(lhs->getCallee()));
                  if (dataMemberExpr) {
                      result.level = kslicer::MainClassInfo::VFH_LEVEL_1;
                      result.materialsMemberExpr = clang::dyn_cast<clang::MemberExpr>(kslicer::RemoveImplicitCast(dataMemberExpr->getBase()));
                      // Получение типа данных, хранящегося в векторе
                      if (result.materialsMemberExpr) {
                        result.vectorType   = result.materialsMemberExpr->getType().getAsString();
                        result.vectorName   = result.materialsMemberExpr->getMemberNameInfo().getAsString();
                        const auto qt       = result.materialsMemberExpr->getType();
                        const auto typeDecl = qt->getAsRecordDecl();
                        auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
                        if(specDecl != nullptr)
                          kslicer::SplitContainerTypes(specDecl, result.containerType, result.containerDataType);
                          ReplaceFirst(result.containerDataType, "struct ", "");
                      }
                      return result;
                  }
              }
          }
      }
    }

    // Проверка на второй тип/уровень вызова, соотвествующий VFH_LEVEL_2: "m_materials[matId]->GetColor()"
    //
    const clang::Expr* baseExpr = kslicer::RemoveImplicitCast(memberExpr->getBase());
    const auto* operatorCallExpr = clang::dyn_cast<clang::CXXOperatorCallExpr>(kslicer::RemoveImplicitCast(baseExpr));
    if (operatorCallExpr && operatorCallExpr->getOperator() == clang::OO_Subscript) {
        const auto* memberExpr2 = clang::dyn_cast<clang::MemberExpr>(kslicer::RemoveImplicitCast(operatorCallExpr->getArg(0)));
        if (memberExpr2) {
            result.level = kslicer::MainClassInfo::VFH_LEVEL_2;
            result.materialsMemberExpr = memberExpr2;
            // Получение типа данных, хранящегося в векторе
            if (result.materialsMemberExpr) {
              result.vectorType   = result.materialsMemberExpr->getType().getAsString();
              result.vectorName   = result.materialsMemberExpr->getMemberNameInfo().getAsString();
              const auto qt       = result.materialsMemberExpr->getType();
              const auto typeDecl = qt->getAsRecordDecl();
              auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
              if(specDecl != nullptr)
                kslicer::SplitContainerTypes(specDecl, result.containerType, result.containerDataType);
                ReplaceFirst(result.containerDataType, "struct ", "");
            }
            return result;
        }
    }

    return result; // Возвращаем пустой результат, если тип вызова не был определен
}


//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class FuncExtractor : public clang::RecursiveASTVisitor<FuncExtractor>
{
public:

  FuncExtractor(const clang::CompilerInstance& a_compiler, kslicer::MainClassInfo& a_codeInfo) : m_compiler(a_compiler), m_sm(a_compiler.getSourceManager()), m_patternImpl(a_codeInfo)
  {

  }

  kslicer::FuncData* pCurrProcessedFunc = nullptr;

  bool VisitCallExpr(clang::CallExpr* call)
  {
    std::string callText = kslicer::GetRangeSourceCode(call->getSourceRange(), m_compiler);
    //std::cout << "  [debug]: callText = '" << debugText.c_str() << "'" << std::endl;

    const clang::FunctionDecl* f = call->getDirectCallee();
    if(f == nullptr)
      return true;

    //std::string debugName = f->getNameAsString();
    //if(debugName.find("CalcSurfFuncAndDerivs") != std::string::npos)
    //{
    //  std::cout << "  [debug]: find call of " << debugName.c_str() << std::endl;
    //}

    if(f->isOverloadedOperator())
      return true;

    std::string fileName = std::string(m_sm.getFilename(f->getSourceRange().getBegin())); // check that we are in test_class.cpp or test_class.h or sms like that;
    if(m_patternImpl.IsInExcludedFolder(fileName))
      return true;

    if(fileName.find(".h") == std::string::npos && fileName.find(".cpp") == std::string::npos && fileName.find(".cxx") == std::string::npos)
      return true;

    kslicer::FuncData func;
    func.name = f->getNameAsString();
    auto ddPos = callText.find("::"); // support for 'BaseClass::Func(...)'
    if(ddPos != std::string::npos)
    {
      const std::string baseClassName = callText.substr(0, ddPos);
      if(baseClassName != m_patternImpl.mainClassName && m_patternImpl.mainClassNames.find(baseClassName) != m_patternImpl.mainClassNames.end())
        func.name = baseClassName + "_" + func.name;
    }

    const auto* memberCall = clang::dyn_cast<clang::CXXMemberCallExpr>(call);
    auto* recordDecl = memberCall != nullptr ? memberCall->getRecordDecl() : nullptr;
    if(memberCall == nullptr && clang::isa<clang::CXXMethodDecl>(f))                             // 'Mat4f::Identity()': static method of a user structure
    {
      const auto* pParent = clang::dyn_cast<clang::CXXMethodDecl>(f)->getParent();
      if(pParent != nullptr && m_patternImpl.mainClassNames.find(pParent->getNameAsString()) == m_patternImpl.mainClassNames.end() && pParent->getNameAsString() != m_patternImpl.mainClassName)
        ProcessStructMethod(f);
    }
    std::string typeName;
    if(recordDecl != nullptr)
    {
      const auto* pType = kslicer::GetTypeForDecl(recordDecl);
      const auto qt = pType->getLocallyUnqualifiedSingleStepDesugaredType();
      typeName = kslicer::CleanTypeName(qt.getAsString());
    }

    const auto pPrefix = m_patternImpl.composPrefix.find(typeName);
    if(pPrefix != m_patternImpl.composPrefix.end())
    {
      func.name = pPrefix->second + "_" + func.name;
      func.hasPrefix = true;
      func.prefixName = pPrefix->second;

      // Resolve the override of the exact overload selected by Clang.
      const auto* method = memberCall->getMethodDecl();
      if(method->isVirtual() && m_patternImpl.composImplASTNode != nullptr)
      {
        if(const auto* overrider = method->getCorrespondingMethodInClass(m_patternImpl.composImplASTNode))
          f = overrider;
      }
      if(const auto* definition = f->getDefinition())
        f = definition;
    }
    else if(kslicer::GetRangeSourceCode(f->getSourceRange(), m_compiler).find("{") == std::string::npos)
    {
      auto pNodeByDecl = m_patternImpl.allMemberFunctions.find(func.name);
      if(pNodeByDecl != m_patternImpl.allMemberFunctions.end())
        f = pNodeByDecl->second;
    }

    func.astNode   = f;
    func.srcRange  = f->getSourceRange();
    func.srcHash   = kslicer::GetHashOfSourceRange(func.srcRange);
    func.isMember  = clang::isa<clang::CXXMethodDecl>(func.astNode);
    func.isKernel  = m_patternImpl.IsKernel(func.name);
    func.isVirtual = f->isVirtualAsWritten();
    func.depthUse  = 0;

    const clang::QualType returnType = f->getReturnType();
    func.retTypeName = returnType.getAsString();
    func.retTypeDecl = nullptr;
    if (const clang::RecordType *recordType = returnType->getAs<clang::RecordType>()) {
      if (const clang::CXXRecordDecl *recordDecl = clang::dyn_cast<clang::CXXRecordDecl>(recordType->getDecl())) {
        func.retTypeDecl = recordDecl;
        // Печатаем имя класса или структуры
        //std::cout << "Function " << f->getNameAsString() << " returns a class or struct: " << recordDecl->getNameAsString() << std::endl;
      }
    }

    //pCurrProcessedFunc->calledMembers.insert(func.name);
  
    if(func.isKernel && pCurrProcessedFunc != nullptr && pCurrProcessedFunc->isKernel)
    {
      kslicer::PrintError(std::string("Calling kernel + '" + func.name + "' from a kernel is not allowed currently, ") + pCurrProcessedFunc->name, func.srcRange, m_sm);
      return true;
    }
    else if(func.isKernel)
      return true;

    if(func.isMember && memberCall != nullptr && !func.hasPrefix)
    {
      const bool isRTX    = kslicer::IsAccelStruct(typeName) && (func.name.find("RayQuery_") != std::string::npos);

      if(func.isVirtual && typeName != m_patternImpl.mainClassName && m_patternImpl.mainClassNames.find(typeName) == m_patternImpl.mainClassNames.end())
      {
        if(isRTX)
          return true;  // do not process HW accelerated 'RayQuery_' calls
        
        auto classiedCallData = ClassifVirtualCall(call);
        std::string buffName  = classiedCallData.vectorName;        

        const clang::MemberExpr* buffMemberExpr = ExtractVCallDataMemberExpr(call, buffName);  // wherther this is in compose class
        if (buffMemberExpr != nullptr) 
        {
          const clang::ValueDecl* valueDecl = buffMemberExpr->getMemberDecl();
          if(valueDecl != nullptr) 
          {
            // Проверяем, что это поле класса
            if (const clang::FieldDecl* fieldDecl = clang::dyn_cast<const clang::FieldDecl>(valueDecl)) 
            {
              // Получаем родительский класс
              if (const clang::CXXRecordDecl* parentClass = clang::dyn_cast<const clang::CXXRecordDecl>(fieldDecl->getParent()))
              {
                const std::string holderName = parentClass->getNameAsString();
                auto holderPrefix = m_patternImpl.composPrefix.find(holderName);
                if(holderPrefix != m_patternImpl.composPrefix.end())
                  buffName = holderPrefix->second + "_" + buffName;
              }
            }
          }
        }

        func.thisTypeName = typeName;
        auto p = m_patternImpl.m_vhierarchy.find(typeName);
        if(p == m_patternImpl.m_vhierarchy.end())
        {
          kslicer::MainClassInfo::VFHHierarchy hierarchy;
          hierarchy.interfaceDecl  = recordDecl;
          hierarchy.interfaceName  = typeName;
          hierarchy.objBufferName  = buffName;
          hierarchy.level          = classiedCallData.level;
          hierarchy.virtualFunctions[func.name] = func;
          m_patternImpl.m_vhierarchy[typeName]  = hierarchy;
        }
        else
          p->second.virtualFunctions[func.name] = func;
      }
      else if(m_patternImpl.mainClassNames.find(typeName) == m_patternImpl.mainClassNames.end()) // condition for exclude function
      {
        ProcessStructMethod(f); // translated together with the structure
        return true;
      }
    }

    usedFunctions[func.srcHash] = func;

    return true;
  }

  bool VisitCXXConstructExpr(clang::CXXConstructExpr* a_construct) // constructors of user structures, explicit or implicit ('Frame frame;')
  {
    const clang::CXXConstructorDecl* pCtor = a_construct->getConstructor();
    if(pCtor == nullptr)
      return true;
    const std::string fileName = std::string(m_sm.getFilename(pCtor->getSourceRange().getBegin()));
    if(!m_patternImpl.IsInExcludedFolder(fileName))
      ProcessStructMethod(pCtor);
    return true;
  }

  kslicer::umap<uint64_t, kslicer::FuncData> usedFunctions;

private:

  /// A method of a user structure is translated as a part of the structure declaration (Slang): remember that it is used
  /// (unused methods are not copied to shaders, see 'MainClassInfo::usedStructMethods') and extract functions which it calls
  /// ('struct Bsdf { float3 Sample(...) { ... SampleCosHemisphere(...) ... } }')
  void ProcessStructMethod(const clang::FunctionDecl* a_method)
  {
    m_patternImpl.usedStructMethods.insert(a_method->getCanonicalDecl());
    const clang::FunctionDecl* pDef = a_method->getDefinition();
    if(pDef != nullptr && pDef->hasBody() && m_visitedStructMethods.insert(pDef).second)
      TraverseDecl(const_cast<clang::FunctionDecl*>(pDef));
  }

  std::unordered_set<const clang::FunctionDecl*> m_visitedStructMethods; ///<! methods of user structures which bodies were traversed (only lookups)
  const clang::CompilerInstance& m_compiler;
  const clang::SourceManager&    m_sm;
  kslicer::MainClassInfo&        m_patternImpl;

};

void kslicer::ProcessFunctionsInQueueBFS(kslicer::MainClassInfo& a_codeInfo, const clang::CompilerInstance& a_compiler, 
                                         std::queue<kslicer::FuncData>& functionsToProcess, kslicer::umap<uint64_t, kslicer::FuncData>& usedFunctions)
{
  FuncExtractor visitor(a_compiler, a_codeInfo); // (2) then repeat this recursivelly in a breadth first manner ...
  while(!functionsToProcess.empty())
  {
    auto currFunc = functionsToProcess.front(); functionsToProcess.pop();

    visitor.pCurrProcessedFunc = &currFunc;
    visitor.TraverseDecl(const_cast<clang::FunctionDecl*>(currFunc.astNode));

    for(auto& f : visitor.usedFunctions)
    {
      auto nextFunc     = f.second;
      nextFunc.depthUse = currFunc.depthUse + 1;
      functionsToProcess.push(nextFunc);
      if(f.second.isMember)
        currFunc.calledMembers.insert(f.second.name);
    }

    if(!currFunc.isKernel)
      usedFunctions[currFunc.srcHash] = currFunc;

    for(auto foundCall : visitor.usedFunctions)
    {
      auto p = usedFunctions.find(foundCall.first);
      if(p == usedFunctions.end())
        usedFunctions[foundCall.first] = foundCall.second;
      else
        p->second.depthUse = std::max(p->second.depthUse, currFunc.depthUse + 1); // if we found func call at 2-nd and 3-td levels, take 3-rd one.
    }

    visitor.usedFunctions.clear();
  }
}

std::vector<kslicer::FuncData> kslicer::SortByDepthInUse(const kslicer::umap<uint64_t, kslicer::FuncData>& usedFunctions)
{
  std::vector<kslicer::FuncData> result; result.reserve(usedFunctions.size());
  for(const auto& f : usedFunctions)
    result.push_back(f.second);

  std::stable_sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.depthUse > b.depthUse; });

  return result;
}

kslicer::FuncData kslicer::FuncDataFromKernel(const kslicer::KernelInfo& k)
{
  kslicer::FuncData func;
  func.name     = k.name;
  func.astNode  = k.astNode;
  func.srcRange = k.astNode->getSourceRange();
  func.srcHash  = GetHashOfSourceRange(func.srcRange);
  func.isMember = true; 
  func.isKernel = true;
  func.depthUse = 0;
  return func;
}

// depthUse is the depth of call from some kernel; functions are sorted by it to put callee before caller in shader code.
// If a function is used by several kernels, take the maximal depth, otherwise callee may get smaller depth than its caller from another kernel.
//
static void MergeUsedFunction(kslicer::umap<uint64_t, kslicer::FuncData>& a_usedFunctions, const std::pair<const uint64_t, kslicer::FuncData>& a_func)
{
  auto p = a_usedFunctions.find(a_func.first);
  if(p == a_usedFunctions.end())
    a_usedFunctions.insert(a_func);
  else
    p->second.depthUse = std::max(p->second.depthUse, a_func.second.depthUse);
}

std::vector<kslicer::FuncData> kslicer::ExtractUsedFunctions(kslicer::MainClassInfo& a_codeInfo, const clang::CompilerInstance& a_compiler)
{
  kslicer::umap<uint64_t, kslicer::FuncData> a_usedFunctions;
  a_usedFunctions.reserve(1000);

  // (1) first traverse kernels as used functions
  for(auto& k : a_codeInfo.kernels)  
  {
    std::queue<kslicer::FuncData>                   functionsToProcess; 
    kslicer::umap<uint64_t, kslicer::FuncData> usedFunctions;
    functionsToProcess.push(FuncDataFromKernel(k.second));

    //if(k.first == "kernel_ContributeToImagePM")
    //{
    //  int a = 2;
    //}

    kslicer::ProcessFunctionsInQueueBFS(a_codeInfo, a_compiler, functionsToProcess, // functionsToProcess => usedFunctions
                                        usedFunctions);

    for(auto f : usedFunctions) {
      if(f.second.isKernel)
        continue;
      if(f.second.isMember)
        k.second.usedMemberFunctions.insert(f);
      else
        MergeUsedFunction(a_usedFunctions, f);
    }
  }
  
  kslicer::uset<uint64_t> controlFunctions;
  if(a_codeInfo.megakernelRTV) 
  {
    for(auto& m : a_codeInfo.mainFunc) 
    {
       if(m.pattern != PATTERN_TP::PATTERN_RTV)
         continue;

       std::queue<FuncData>                            functionsToProcess; 
       kslicer::umap<uint64_t, kslicer::FuncData> usedFunctions;
       kslicer::FuncData func; // FuncDataFromControlFunction
       func.name     = m.Name;
       func.astNode  = m.Node;
       func.srcRange = m.Node->getSourceRange();
       func.srcHash  = GetHashOfSourceRange(func.srcRange);
       func.isMember = true; 
       func.isKernel = false;
       func.depthUse = 0;
       functionsToProcess.push(func);
       controlFunctions.insert(func.srcHash);

       kslicer::ProcessFunctionsInQueueBFS(a_codeInfo, a_compiler, functionsToProcess, // functionsToProcess => usedFunctions
                                           usedFunctions);

       for(auto f : usedFunctions) 
       {
         if(f.first == func.srcHash)
           continue;
         if(f.second.isMember)
           m.usedMemberFunctions.insert(f);
         else
           MergeUsedFunction(a_usedFunctions, f);
       }
    }
  }

  return kslicer::SortByDepthInUse(a_usedFunctions);
}

std::vector<kslicer::FuncData> kslicer::ExtractUsedFromVFH(kslicer::MainClassInfo& a_codeInfo, const clang::CompilerInstance& a_compiler, kslicer::umap<uint64_t, kslicer::FuncData>& usedFunctions)
{
  std::queue<FuncData> functionsToProcess;

  for(const auto& p : a_codeInfo.m_vhierarchy) {
    for(const auto& impl : p.second.implementations) {
      for(const auto& f : impl.memberFunctions) { 
        kslicer::FuncData func;
        func.name     = f.name;
        func.astNode  = f.decl;
        //std::string funText = kslicer::GetRangeSourceCode(func.astNode->getSourceRange(), a_compiler);
        //std::cout << funText.c_str() << std::endl;
        func.srcRange = f.decl->getSourceRange();
        func.srcHash  = GetHashOfSourceRange(func.srcRange);
        func.isMember = true; // isa<clang::CXXMethodDecl>(kernel.astNode);
        func.isKernel = true; // force exclude function itself from functions list
        func.depthUse = 0;
        functionsToProcess.push(func);
      }
    }
  }

  kslicer::ProcessFunctionsInQueueBFS(a_codeInfo, a_compiler, functionsToProcess, // functionsToProcess => usedFunctions
                                      usedFunctions);

  return kslicer::SortByDepthInUse(usedFunctions);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class DataExtractor : public clang::RecursiveASTVisitor<DataExtractor>
{
public:

  kslicer::FuncData* pCurrFuncData = nullptr;

  DataExtractor(const clang::CompilerInstance& a_compiler, kslicer::MainClassInfo& a_codeInfo,
                kslicer::umap<std::string, kslicer::DataMemberInfo>& a_members, kslicer::umap<std::string, kslicer::UsedContainerInfo>& a_auxContainers) :
                m_compiler(a_compiler), m_sm(a_compiler.getSourceManager()), m_codeInfo(a_codeInfo), m_usedMembers(a_members), m_auxContainers(a_auxContainers)
  {

  }

  bool VisitMemberExpr(clang::MemberExpr* expr)
  {
    //std::string debugText = kslicer::GetRangeSourceCode(expr->getSourceRange(), m_compiler);

    std::string setter, containerName;
    if(kslicer::CheckSettersAccess(expr, &m_codeInfo, m_compiler, &setter, &containerName))
    {
      clang::QualType qt = expr->getType(); //
      kslicer::UsedContainerInfo container;
      container.type     = qt.getAsString();
      container.name     = setter + "_" + containerName;
      container.kind     = kslicer::GetKindOfType(qt);
      container.isConst  = qt.isConstQualified();
      container.isSetter = true;
      container.setterPrefix = setter;
      container.setterSuffix = containerName;
      m_auxContainers[container.name] = container;
      return true;
    }

    clang::ValueDecl* pValueDecl = expr->getMemberDecl();
    if(!clang::isa<clang::FieldDecl>(pValueDecl))
      return true;

    clang::FieldDecl* pFieldDecl  = clang::dyn_cast<clang::FieldDecl>(pValueDecl);
    clang::RecordDecl* pRecodDecl = pFieldDecl->getParent();

    const std::string thisTypeName = kslicer::CleanTypeName(pRecodDecl->getNameAsString());
    const auto pPrefix             = m_codeInfo.composPrefix.find(thisTypeName);

    std::string prefixName = "";
    if(pPrefix != m_codeInfo.composPrefix.end())
      prefixName = pPrefix->second;
    else if(m_codeInfo.mainClassNames.find(thisTypeName) == m_codeInfo.mainClassNames.end()) 
      return true;          

    // process access to arguments payload->xxx
    //
    clang::Expr* baseExpr = expr->getBase();
    assert(baseExpr != nullptr);

    auto baseName = kslicer::GetRangeSourceCode(baseExpr->getSourceRange(), m_compiler);
    auto member   = kslicer::ExtractMemberInfo(pFieldDecl, m_compiler.getASTContext());
    if(prefixName != "") {
      member.name        = prefixName + "_" + member.name;
      member.hasPrefix   = true;
      member.prefixName  = pPrefix->second;
    }

    if(member.name == "")
      return true;
    
    for(auto compos : m_codeInfo.composPrefix) { // don't add composed members themselves in used members list
      if(compos.second == member.name)
        if(m_codeInfo.composIntersection.find(compos.first) == m_codeInfo.composIntersection.end()) // except if we have Intersection shaders fro them
          return true;
    }
    // std::cout << "  [DataExtractor]: found " << thisTypeName.c_str() << "::" << member.name.c_str() << std::endl;

    m_usedMembers[member.name] = member;

    return true;
  }

  bool VisitCXXMemberCallExpr(clang::CXXMemberCallExpr* call)
  { 
    std::string debugText = kslicer::GetRangeSourceCode(call->getSourceRange(), m_compiler);

    if(kslicer::IsCalledWithArrowAndVirtual(call))
    {
      auto buffAndOffset = kslicer::GetVFHAccessNodes(call, m_compiler);
      if(buffAndOffset.buffName != "" && buffAndOffset.offsetName != "")
      {
        for(auto container : m_codeInfo.usedProbably) // if container is used inside curr interface impl, add it to usedContainers list for current kernel  
        {
          if(container.second.interfaceName == buffAndOffset.interfaceName) 
          {
            auto member = kslicer::ExtractMemberInfo(container.second.astNode, m_compiler.getASTContext());
            member.name = container.first;
            m_usedMembers[member.name] = member;
          }
        }
      }
    }
    
    //std::cout << "  [DataExtractor]: catch " << fname.c_str() << std::endl;

    return true;
  }

private:
  const clang::CompilerInstance& m_compiler;
  const clang::SourceManager&    m_sm;
  kslicer::MainClassInfo&        m_codeInfo;
  kslicer::umap<std::string, kslicer::DataMemberInfo>& m_usedMembers;
  kslicer::umap<std::string, kslicer::UsedContainerInfo>& m_auxContainers;

};

kslicer::umap<std::string, kslicer::DataMemberInfo> kslicer::ExtractUsedMemberData(kslicer::KernelInfo* pKernel, const kslicer::FuncData& a_funcData, const std::vector<kslicer::FuncData>& a_otherMembers,
                                                                                        kslicer::umap<std::string, kslicer::UsedContainerInfo>& a_auxContainers, 
                                                                                        MainClassInfo& a_codeInfo, const clang::CompilerInstance& a_compiler)
{
  kslicer::umap<std::string, kslicer::DataMemberInfo> result;
  kslicer::umap<std::string, kslicer::FuncData>       allMembers;

  for(auto f : a_otherMembers)
    allMembers[f.name] = f;

  //process a_funcData.astNode to get all accesed data, then recursivelly process calledMembers
  //
  std::queue<FuncData> functionsToProcess;
  functionsToProcess.push(a_funcData);

  DataExtractor visitor(a_compiler, a_codeInfo, result, a_auxContainers);

  while(!functionsToProcess.empty())
  {
    auto currFunc = functionsToProcess.front(); functionsToProcess.pop();

    // (1) process curr function to get all accesed data
    //
    visitor.pCurrFuncData = &currFunc;
    visitor.TraverseDecl(const_cast<clang::FunctionDecl*>(currFunc.astNode));

    // (2) then recursivelly process calledMembers
    //
    for(auto nextFuncName : currFunc.calledMembers)
    {
      auto pNext = allMembers.find(nextFuncName);
      if(pNext != allMembers.end())
        functionsToProcess.push(pNext->second);
    }
  }

  return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
static bool IsBufferName(const std::string& a_name, const kslicer::KernelInfo& k)
{
  for(const auto& arg : k.args)
    if(arg.name == a_name)
      return true;
  for(const auto& container : k.usedContainers)
    if(container.second.name == a_name)
      return true;
  return false;
}

static std::string BufferNameOfExpr(const clang::Expr* a_expr, const kslicer::KernelInfo& k) // 'm_vec' or kernel argument 'a_data'
{
  a_expr = a_expr->IgnoreParenImpCasts();
  std::string name;
  if(clang::isa<clang::MemberExpr>(a_expr))
    name = clang::dyn_cast<clang::MemberExpr>(a_expr)->getMemberDecl()->getNameAsString();
  else if(clang::isa<clang::DeclRefExpr>(a_expr) && clang::isa<clang::ParmVarDecl>(clang::dyn_cast<clang::DeclRefExpr>(a_expr)->getDecl()))
    name = clang::dyn_cast<clang::DeclRefExpr>(a_expr)->getDecl()->getNameAsString();
  return IsBufferName(name, k) ? name : std::string("");
}

std::string kslicer::LocalGlobalPointerOffsetName(const clang::VarDecl* a_var) { return a_var->getNameAsString() + "Offset"; }

const clang::Expr* kslicer::StripPointerAdditions(const clang::Expr* a_expr, std::vector<const clang::Expr*>* a_pAdds)
{
  const clang::Expr* expr = (a_expr == nullptr) ? nullptr : a_expr->IgnoreParenImpCasts();
  std::vector<const clang::Expr*> adds;
  while(expr != nullptr && clang::isa<clang::BinaryOperator>(expr) && clang::dyn_cast<clang::BinaryOperator>(expr)->getOpcode() == clang::BO_Add)
  {
    const auto bo = clang::dyn_cast<clang::BinaryOperator>(expr);
    const clang::Expr* ptr = bo->getLHS();
    const clang::Expr* add = bo->getRHS();
    if(!ptr->getType()->isPointerType())
      std::swap(ptr, add);
    if(!ptr->getType()->isPointerType())
      break;
    adds.push_back(add);
    expr = ptr->IgnoreParenImpCasts();
  }
  if(a_pAdds != nullptr)
    a_pAdds->insert(a_pAdds->end(), adds.rbegin(), adds.rend()); // in the order of source code
  return expr;
}

kslicer::GlobalPtrMatch kslicer::MatchLocalGlobalPointerVar(const clang::VarDecl* a_var, const KernelInfo& k, const clang::CompilerInstance& a_compiler)
{
  kslicer::GlobalPtrMatch res;
  if(a_var == nullptr || clang::isa<clang::ParmVarDecl>(a_var) || !a_var->hasLocalStorage() || !a_var->getType()->isPointerType() || a_var->getInit() == nullptr)
    return res;
  return MatchGlobalPointer(a_var->getInit(), k, a_compiler);
}

kslicer::GlobalPtrMatch kslicer::MatchGlobalPointer(const clang::Expr* a_expr, const KernelInfo& k, const clang::CompilerInstance& a_compiler)
{
  kslicer::GlobalPtrMatch res;
  if(a_expr == nullptr)
    return res;
  const clang::Expr* expr = a_expr->IgnoreParenImpCasts();
  
  if(clang::isa<clang::CXXMemberCallExpr>(expr)) // 'm_vec.data()'
  {
    const auto call = clang::dyn_cast<clang::CXXMemberCallExpr>(expr);
    const auto pMethod = call->getMethodDecl();
    if(pMethod != nullptr && pMethod->getNameAsString() == "data" && call->getNumArgs() == 0 && call->getImplicitObjectArgument() != nullptr)
    {
      res.container = BufferNameOfExpr(call->getImplicitObjectArgument(), k);
      res.valid     = (res.container != "");
    }
  }
  else if(clang::isa<clang::DeclRefExpr>(expr))
  {
    const auto pDecl = clang::dyn_cast<clang::DeclRefExpr>(expr)->getDecl();
    if(clang::isa<clang::ParmVarDecl>(pDecl) && pDecl->getType()->isPointerType()) // kernel buffer argument 'a_data'
    {
      res.container = BufferNameOfExpr(expr, k);
      res.valid     = (res.container != "");
    }
    else if(clang::isa<clang::VarDecl>(pDecl))                                       // local pointer variable 'p'
    {
      const auto pVar = clang::dyn_cast<clang::VarDecl>(pDecl);
      auto varMatch   = MatchLocalGlobalPointerVar(pVar, k, a_compiler);
      if(varMatch.valid)
      {
        res.valid     = true;
        res.container = varMatch.container;
        res.localVar  = pVar;
      }
    }
  }
  else if(clang::isa<clang::UnaryOperator>(expr) && clang::dyn_cast<clang::UnaryOperator>(expr)->getOpcode() == clang::UO_AddrOf) // '&m_vec[e]', '&p[e]'
  {
    const clang::Expr* sub  = clang::dyn_cast<clang::UnaryOperator>(expr)->getSubExpr()->IgnoreParenImpCasts();
    const clang::Expr* base = nullptr;
    const clang::Expr* idx  = nullptr;
    if(clang::isa<clang::CXXOperatorCallExpr>(sub) && clang::dyn_cast<clang::CXXOperatorCallExpr>(sub)->getOperator() == clang::OO_Subscript)
    {
      base = clang::dyn_cast<clang::CXXOperatorCallExpr>(sub)->getArg(0);
      idx  = clang::dyn_cast<clang::CXXOperatorCallExpr>(sub)->getArg(1);
    }
    else if(clang::isa<clang::ArraySubscriptExpr>(sub))
    {
      base = clang::dyn_cast<clang::ArraySubscriptExpr>(sub)->getBase();
      idx  = clang::dyn_cast<clang::ArraySubscriptExpr>(sub)->getIdx();
    }
    if(base != nullptr)
    {
      const std::string name = BufferNameOfExpr(base, k);
      if(name != "")
      {
        res.valid      = true;
        res.container  = name;
        res.offsetExprs.push_back(idx);
      }
      else
      {
        auto baseMatch = MatchGlobalPointer(base, k, a_compiler); // '&p[e]' for local pointer 'p'
        if(baseMatch.valid)
        {
          res = baseMatch;
          res.offsetExprs.push_back(idx);
        }
      }
    }
  }
  else if(clang::isa<clang::BinaryOperator>(expr) && clang::dyn_cast<clang::BinaryOperator>(expr)->getOpcode() == clang::BO_Add) // 'ptr + e', 'e + ptr'
  {
    const auto bo = clang::dyn_cast<clang::BinaryOperator>(expr);
    const clang::Expr* ptr = bo->getLHS();
    const clang::Expr* add = bo->getRHS();
    if(!ptr->getType()->isPointerType())
      std::swap(ptr, add);
    auto ptrMatch = MatchGlobalPointer(ptr, k, a_compiler); // 'ptr' itself may be 'm_vec.data() + a', so 'm_vec.data() + a + b'
    if(ptrMatch.valid)
    {
      res = ptrMatch;
      res.offsetExprs.push_back(add);
    }
  }

  return res;
}

std::vector<kslicer::ArgMatch> kslicer::MatchCallArgsForKernel(clang::CallExpr* call, const KernelInfo& k, const clang::CompilerInstance& a_compiler)
{
  std::vector<kslicer::ArgMatch> result;
  const clang::FunctionDecl* fDecl = call->getDirectCallee();
  if(fDecl == nullptr || clang::isa<clang::CXXOperatorCallExpr>(call))
    return result;

  //std::string debugText = kslicer::GetRangeSourceCode(call->getSourceRange(), a_compiler);

  for(size_t i=0;i<call->getNumArgs() && i < fDecl->getNumParams();i++)
  {
    const clang::ParmVarDecl* formalArg = fDecl->getParamDecl(i);
    const clang::Expr*        actualArg = call->getArg(i);
    const clang::QualType     qtFormal  = formalArg->getType();
    //const clang::QualType     qtActual  = actualArg->getType();
    std::string formalTypeName          = qtFormal.getAsString();

    std::string formalName = formalArg->getNameAsString();
    
    if(qtFormal->isPointerType()) // pointer to global memory in any form, see 'GlobalPtrMatch'
    {
      auto match = MatchGlobalPointer(actualArg, k, a_compiler);
      if(match.valid)
      {
        ArgMatch arg;
        arg.formal    = formalName;
        arg.actual    = match.container;
        arg.type      = formalTypeName;
        arg.argId     = i;
        arg.isPointer = true;
        result.push_back(arg);
        continue;
      }
    }

    std::string actualText = kslicer::GetRangeSourceCode(actualArg->getSourceRange(), a_compiler);
    if(actualText.find(".data()") != std::string::npos)
      actualText = actualText.substr(0, actualText.find(".data()"));

    for(const auto& argOfCurrKernel : k.args)
    {
      if(argOfCurrKernel.name == actualText)
      {
        ArgMatch arg;
        arg.formal    = formalName;
        arg.actual    = actualText;
        arg.type      = formalTypeName;
        arg.argId     = i;
        arg.isPointer = (qtFormal->isPointerType());
        result.push_back(arg);
      }
    }

    for(const auto& container : k.usedContainers)
    {
      if(container.second.name == actualText)
      {
        ArgMatch arg;
        arg.formal    = formalName;
        arg.actual    = actualText;
        arg.type      = formalTypeName;
        arg.argId     = i;
        arg.isPointer = (qtFormal->isPointerType());
        result.push_back(arg);
      }
    }
  }

  return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class CallsCollector : public clang::RecursiveASTVisitor<CallsCollector>
{
public:
  std::vector<const clang::CallExpr*> calls;
  bool VisitCallExpr(clang::CallExpr* call)
  {
    if(!clang::isa<clang::CXXOperatorCallExpr>(call) && !clang::isa<clang::CXXMemberCallExpr>(call) && call->getDirectCallee() != nullptr)
      calls.push_back(call);
    return true;
  }
};

static std::vector<const clang::CallExpr*> CollectCalls(const clang::FunctionDecl* a_func)
{
  CallsCollector collector;
  if(a_func != nullptr && a_func->hasBody())
    collector.TraverseStmt(const_cast<clang::Stmt*>(a_func->getBody()));
  return collector.calls;
}

static bool IsFreeFunction(const clang::FunctionDecl* a_func) { return a_func != nullptr && !clang::isa<clang::CXXMethodDecl>(a_func); }

void kslicer::ExpandShittyFunctions(std::vector<ShittyFunction>& a_shittyFunctions, const kslicer::umap<std::string, kslicer::FuncData>& a_functions, const clang::CompilerInstance& a_compiler)
{
  kslicer::uset<std::string> names;
  for(const auto& f : a_shittyFunctions)
    names.insert(f.ShittyName());

  for(size_t fId = 0; fId < a_shittyFunctions.size(); fId++) // vector grows inside the loop
  {
    const ShittyFunction shit = a_shittyFunctions[fId];
    auto pFunc = a_functions.find(shit.originalName);
    if(pFunc == a_functions.end() || !IsFreeFunction(pFunc->second.astNode))
      continue;
    const clang::FunctionDecl* fDecl = pFunc->second.astNode;

    for(const clang::CallExpr* call : CollectCalls(fDecl))
    {
      const clang::FunctionDecl* callee = call->getDirectCallee();
      if(!IsFreeFunction(callee) || a_functions.find(callee->getNameAsString()) == a_functions.end())
        continue;

      ShittyFunction nested;
      nested.originalName = callee->getNameAsString();
      for(unsigned i=0; i<call->getNumArgs() && i < callee->getNumParams(); i++)
      {
        const clang::ParmVarDecl* formal = callee->getParamDecl(i);
        if(!formal->getType()->isPointerType())
          continue;
        const clang::Expr* arg = StripPointerAdditions(call->getArg(i)); // a_data + k + ...
        if(!clang::isa<clang::DeclRefExpr>(arg))
          continue;
        const auto pParam = clang::dyn_cast<clang::ParmVarDecl>(clang::dyn_cast<clang::DeclRefExpr>(arg)->getDecl());
        if(pParam == nullptr || pParam->getDeclContext() != fDecl)
          continue;
        for(const auto& p : shit.pointers)
        {
          if(p.formal != pParam->getNameAsString())
            continue;
          ArgMatch match = p;
          match.formal = formal->getNameAsString();
          match.type   = formal->getType().getAsString();
          match.argId  = i;
          nested.pointers.push_back(match);
          break;
        }
      }

      if(!nested.pointers.empty() && names.find(nested.ShittyName()) == names.end())
      {
        names.insert(nested.ShittyName());
        a_shittyFunctions.push_back(nested);
      }
    }
  }
}

kslicer::uset<std::string> kslicer::FunctionsWithUsualCalls(const std::vector<const KernelInfo*>& a_kernels, const kslicer::umap<std::string, kslicer::FuncData>& a_functions, 
                                                            const kslicer::uset<std::string>& a_namesWithCopies, const clang::CompilerInstance& a_compiler)
{
  kslicer::uset<std::string> usual;
  
  // (1) calls from kernels and member functions: usual call if there are no pointers to global memory in arguments
  //
  for(const KernelInfo* pKernel : a_kernels)
  {
    std::vector<const clang::FunctionDecl*> bodies = {pKernel->astNode};
    for(const auto& member : pKernel->usedMemberFunctions)
      bodies.push_back(member.second.astNode);
    for(const clang::FunctionDecl* body : bodies)
    {
      for(const clang::CallExpr* call : CollectCalls(body))
      {
        const clang::FunctionDecl* callee = call->getDirectCallee();
        if(!IsFreeFunction(callee))
          continue;
        bool global = false;
        for(unsigned i=0; i<call->getNumArgs() && i < callee->getNumParams() && !global; i++)
          global = callee->getParamDecl(i)->getType()->isPointerType() && MatchGlobalPointer(call->getArg(i), *pKernel, a_compiler).valid;
        if(!global)
          usual.insert(callee->getNameAsString());
      }
    }
  }

  // (2) original versions of functions call original versions of other functions
  //
  bool changed = true;
  kslicer::uset<std::string> processed;
  while(changed)
  {
    changed = false;
    for(const auto& f : a_functions)
    {
      if(!IsFreeFunction(f.second.astNode) || processed.find(f.first) != processed.end())
        continue;
      const bool hasOriginal = (a_namesWithCopies.find(f.first) == a_namesWithCopies.end()) || (usual.find(f.first) != usual.end());
      if(!hasOriginal)
        continue;
      processed.insert(f.first);
      changed = true;
      for(const clang::CallExpr* call : CollectCalls(f.second.astNode))
        usual.insert(call->getDirectCallee()->getNameAsString());
    }
  }

  return usual;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class ArgMatcher : public clang::RecursiveASTVisitor<ArgMatcher>
{
public:

  ArgMatcher(const clang::CompilerInstance& a_compiler, kslicer::MainClassInfo& a_codeInfo, std::vector< kslicer::umap<std::string, std::string> >& a_match, std::string a_funcName) :
             m_compiler(a_compiler), m_sm(a_compiler.getSourceManager()), m_patternImpl(a_codeInfo), m_argMatch(a_match), m_currFuncName(a_funcName)
  {

  }

  bool VisitCallExpr(clang::CallExpr* call)
  {
    const clang::FunctionDecl* fDecl = call->getDirectCallee();
    if(fDecl == nullptr)             // definitely can't process nullpointer
      return true;

    std::string fname = fDecl->getNameInfo().getName().getAsString();
    if(fname != m_currFuncName)
      return true;

    kslicer::umap<std::string, std::string> agrMap;
    for(size_t i=0;i<call->getNumArgs();i++)
    {
      const clang::ParmVarDecl* formalArg = fDecl->getParamDecl(i);
      const clang::Expr*        actualArg = call->getArg(i);
      const clang::QualType     qtFormal  = formalArg->getType();
      //const clang::QualType     qtActual  = actualArg->getType();
      std::string formalTypeName          = qtFormal.getAsString();

      bool supportedContainerType = (formalTypeName.find("Texture") != std::string::npos) ||
                                    (formalTypeName.find("Image") != std::string::npos)   ||
                                    (formalTypeName.find("vector") != std::string::npos)  ||
                                    (formalTypeName.find("Sampler") != std::string::npos) ||
                                    (formalTypeName.find("sampler") != std::string::npos);

      if(qtFormal->isPointerType() || (qtFormal->isReferenceType() && supportedContainerType))
      {
        std::string formalName = formalArg->getNameAsString();
        std::string actualText = kslicer::GetRangeSourceCode(actualArg->getSourceRange(), m_compiler);
        if(actualText.find(".data()") != std::string::npos)
          actualText = actualText.substr(0, actualText.find(".data()"));
        //TODO: for pointers we should support pointrer arithmatic here ... or not?
        agrMap[formalName] = actualText;
      }
    }

    if(!agrMap.empty())
      m_argMatch.push_back(agrMap);

    return true;
  }

private:
  const clang::CompilerInstance& m_compiler;
  const clang::SourceManager&    m_sm;
  kslicer::MainClassInfo&        m_patternImpl;
  std::vector< kslicer::umap<std::string, std::string> >& m_argMatch;
  std::string                    m_currFuncName;
};


std::vector< kslicer::umap<std::string, std::string> > kslicer::ArgMatchTraversal(kslicer::KernelInfo* pKernel, const kslicer::FuncData& a_funcData, const std::vector<kslicer::FuncData>& a_otherMambers,
                                                                                       MainClassInfo& a_codeInfo, const clang::CompilerInstance& a_compiler)
{
  std::vector< kslicer::umap<std::string, std::string> > result;
  ArgMatcher visitor(a_compiler, a_codeInfo, result, a_funcData.name);
  visitor.TraverseDecl(const_cast<clang::CXXMethodDecl*>(pKernel->astNode));
  return result;
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

struct TypedefChainResult 
{
  std::string initialTypeName;
  std::string finalTypeName;
};

TypedefChainResult getTypedefChain(clang::TypedefNameDecl* tDecl) 
{
  TypedefChainResult result;
  if (!tDecl)
    return result; // Проверяем, что tDecl не равен nullptr
  
  // Получаем имя конечного типа
  result.finalTypeName = tDecl->getNameAsString();
  // Извлекаем связанный тип
  clang::QualType currentType = tDecl->getUnderlyingType();
  // Обозначаем начальный тип как потенциально тот же, что и итоговый
  const clang::Type* typePtr = currentType.getTypePtrOrNull();

  while (typePtr) 
  {
    if (typePtr->isTypedefNameType()) 
    {
      const clang::TypedefType* typedefType = typePtr->getAs<clang::TypedefType>();
      if(typedefType == nullptr)
        break;
      // Переходим на следующее объявление typedef
      auto tDecl2 = typedefType->getDecl();
      currentType = tDecl2->getUnderlyingType();
      typePtr = currentType.getTypePtrOrNull();
    } 
    else 
    {
      // Как только мы не можем больше кастовать к TypedefType,
      // этот тип и есть начальный
      result.initialTypeName = currentType.getAsString();
      break;
    }
  }
  
  return result;
}

class DeclExtractor : public clang::RecursiveASTVisitor<DeclExtractor>
{
public:

  DeclExtractor(const clang::CompilerInstance& a_compiler, const std::vector<kslicer::DeclInClass>& a_listedNames) : m_compiler(a_compiler), m_sm(a_compiler.getSourceManager())
  {
    for(const auto& decl : a_listedNames)
      usedDecls[decl.name] = decl;
  }

  kslicer::umap<std::string, kslicer::DeclInClass> usedDecls;

  bool VisitCXXRecordDecl(clang::CXXRecordDecl* record)
  {
    const auto pType = kslicer::GetTypeForDecl(record);
    const auto qt    = pType->getLocallyUnqualifiedSingleStepDesugaredType();
    const std::string typeName = qt.getAsString();

    const auto ddPos = typeName.find("::");
    if(ddPos == std::string::npos)
      return true;

    const std::string key = typeName.substr(ddPos+2);
    auto p = usedDecls.find(key);
    if(p != usedDecls.end())
    {
      p->second.srcRange  = record->getSourceRange();
      p->second.srcHash   = kslicer::GetHashOfSourceRange( p->second.srcRange);
      p->second.extracted = true;
    }

    return true;
  }

  bool VisitVarDecl(clang::VarDecl* var)
  {
    if(var->isImplicit() || !var->isConstexpr())
      return true;

    const clang::QualType qt = var->getType();
    const auto typePtr = qt.getTypePtr();
    if(typePtr->isPointerType())
      return true;

    auto p = usedDecls.find(var->getNameAsString());
    if(p != usedDecls.end())
    {
      const clang::Expr* initExpr = var->getAnyInitializer();
      if(initExpr != nullptr)
      {
        p->second.srcRange  = initExpr->getSourceRange();
        p->second.srcHash   = kslicer::GetHashOfSourceRange(p->second.srcRange);
        p->second.extracted = true;
      }
    }

    return true;
  }

  bool VisitTypedefDecl(clang::TypedefDecl* tDecl)
  {
    auto p = usedDecls.find(tDecl->getNameAsString());
    if(p != usedDecls.end())
    {
      auto chainRes = getTypedefChain(tDecl);
      if(chainRes.initialTypeName != "")
        p->second.type = chainRes.initialTypeName;
        
      p->second.srcRange  = tDecl->getSourceRange();
      p->second.srcHash   = kslicer::GetHashOfSourceRange(p->second.srcRange);
      p->second.extracted = true;
    }
    return true;
  }

private:
  const clang::CompilerInstance& m_compiler;
  const clang::SourceManager&    m_sm;
};


std::vector<kslicer::DeclInClass> kslicer::ExtractUsedTC(const std::vector<kslicer::DeclInClass>& a_listedNames, const clang::CXXRecordDecl* classAstNode, const clang::CompilerInstance& a_compiler)
{
  DeclExtractor visitor(a_compiler, a_listedNames);
  visitor.TraverseDecl(const_cast<clang::CXXRecordDecl*>(classAstNode));

  std::vector<kslicer::DeclInClass> result(a_listedNames.size());
  for(const auto& decl : visitor.usedDecls)
    result[decl.second.order] = decl.second;

  return result;
}

const char* GetClangToolingErrorCodeMessage(int code);

std::vector<kslicer::DeclInClass> kslicer::ExtractTCFromClass(const std::string& a_className, const clang::CXXRecordDecl* classAstNode,
                                                              const clang::CompilerInstance& compiler, clang::tooling::ClangTool& Tool)
{
  auto structMatcher = kslicer::MakeMatch_StructDeclInsideClass(a_className);
  auto varMatcher    = kslicer::MakeMatch_VarDeclInsideClass(a_className);
  auto tpdefMatcher  = kslicer::MakeMatch_TypedefInsideClass(a_className);

  clang::ast_matchers::MatchFinder finder;
  kslicer::TC_Extractor typeAndConstantsHandler(compiler);
  finder.addMatcher(clang::ast_matchers::traverse(clang::TK_IgnoreUnlessSpelledInSource, structMatcher), &typeAndConstantsHandler);
  finder.addMatcher(clang::ast_matchers::traverse(clang::TK_IgnoreUnlessSpelledInSource, varMatcher),    &typeAndConstantsHandler);
  finder.addMatcher(clang::ast_matchers::traverse(clang::TK_IgnoreUnlessSpelledInSource, tpdefMatcher),  &typeAndConstantsHandler);

  auto res = Tool.run(clang::tooling::newFrontendActionFactory(&finder).get());
  std::cout << "  [TC_Extractor]: end process constants and structs:\t" << GetClangToolingErrorCodeMessage(res) << std::endl;

  std::vector<kslicer::DeclInClass> usedDecls;
  usedDecls.reserve(typeAndConstantsHandler.foundDecl.size());
  for(const auto decl : typeAndConstantsHandler.foundDecl)
    usedDecls.push_back(decl.second);

  std::sort(usedDecls.begin(), usedDecls.end(), [](const auto& a, const auto& b) { return a.order < b.order; } );
  return kslicer::ExtractUsedTC(usedDecls, classAstNode, compiler);
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

std::vector<const kslicer::KernelInfo*> kslicer::extractUsedKernelsByName(const kslicer::uset<std::string>& a_usedNames, const kslicer::umap<std::string, KernelInfo>& a_kernels)
{
  std::vector<const kslicer::KernelInfo*> result;
  result.reserve(16);
  for(const auto& name : a_usedNames)
  {
    auto p = a_kernels.find(name);
    if(p != a_kernels.end())
      result.push_back(&p->second);
  }
  return result;
}

kslicer::DATA_KIND kslicer::GetKindOfType(const clang::QualType qt)
{
  std::string typeName = qt.getAsString();

  bool isContainer = false;
  std::string containerType, containerDataType;

  const clang::Type* fieldTypePtr = qt.getTypePtr();
  if(fieldTypePtr != nullptr)
  {
    auto typeDecl = fieldTypePtr->getAsRecordDecl();
    isContainer = (typeDecl != nullptr) && clang::isa<clang::ClassTemplateSpecializationDecl>(typeDecl);
    if(isContainer)
    {
      auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
      kslicer::SplitContainerTypes(specDecl, containerType, containerDataType);
    }
  }

  DATA_KIND kind = DATA_KIND::KIND_UNKNOWN;
  if(qt->isPointerType())
  {
    auto dataType     = qt->getPointeeType();
    containerDataType = kslicer::CleanTypeName(dataType.getAsString());

    if(kslicer::IsAccelStruct(containerDataType))
      kind = kslicer::DATA_KIND::KIND_ACCEL_STRUCT;
    else if(kslicer::IsCombinedImageSamplerTypeName(containerDataType))
      kind = kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED;
    else
      kind = kslicer::DATA_KIND::KIND_POINTER;
  }
  else if(isContainer)
  {
    containerType     = kslicer::CleanTypeName(containerType);
    containerDataType = kslicer::CleanTypeName(containerDataType);

    if(kslicer::IsTextureContainer(containerType))
    {
      kind = kslicer::DATA_KIND::KIND_TEXTURE;
    }
    else if(containerType == "shared_ptr" || containerType == "unique_ptr")
    {
      if(kslicer::IsAccelStruct(containerDataType))
        kind = kslicer::DATA_KIND::KIND_ACCEL_STRUCT;
      else if(kslicer::IsCombinedImageSamplerTypeName(containerDataType))
        kind = kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED;
    }
    else if(containerType.find("vector") != std::string::npos)
    {
      kind = kslicer::DATA_KIND::KIND_VECTOR;

      auto typeDecl     = fieldTypePtr->getAsRecordDecl();
      auto specDecl     = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
      auto typeOfData   = specDecl->getTemplateArgs()[0].getAsType();
      auto typePtr2     = typeOfData.getTypePtr();

      if(typePtr2 != nullptr)
      {
        auto typeDecl2    = typePtr2->getAsRecordDecl();
        bool isContainer2 = (typeDecl2 != nullptr) && clang::isa<clang::ClassTemplateSpecializationDecl>(typeDecl2);
        if(isContainer2)
        {
          auto specDecl2 = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl2);
          kslicer::SplitContainerTypes(specDecl2, containerType, containerDataType);
          containerDataType = kslicer::CleanTypeName(containerDataType);
          if(kslicer::IsCombinedImageSamplerTypeName(containerDataType))
            kind = kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY;
          else
            kind = kslicer::DATA_KIND::KIND_VECTOR;
        }
        else if(typeOfData->isPointerType())
        {
          auto dataType2 = typeOfData->getPointeeType();
          containerDataType = kslicer::CleanTypeName(dataType2.getAsString());
          if(kslicer::IsCombinedImageSamplerTypeName(containerDataType))
            kind = kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY;
          else
            kind = kslicer::DATA_KIND::KIND_VECTOR;
        }
      }
      else
        kind = kslicer::DATA_KIND::KIND_VECTOR;
    }
    else
      kind = kslicer::DATA_KIND::KIND_VECTOR;
  }
  else
    kind = kslicer::DATA_KIND::KIND_POD;
  return kind;
}

kslicer::DECL_IN_CLASS kslicer::GetKindOfDecl(const clang::TypeDecl* node)
{
  const clang::TypedefNameDecl* typedefDecl = clang::dyn_cast<clang::TypedefNameDecl>(node);
  if(typedefDecl != nullptr)
    return DECL_IN_CLASS::DECL_TYPEDEF;
  
  const clang::RecordDecl* recordDecl = llvm::dyn_cast<clang::RecordDecl>(node);
  if(recordDecl->isStruct())
    return DECL_IN_CLASS::DECL_STRUCT;
  
  clang::QualType qualType = kslicer::GetTypeForDecl(node)->getCanonicalTypeInternal();
  if (qualType.isConstQualified())
    return DECL_IN_CLASS::DECL_CONSTANT;
  
  return DECL_IN_CLASS::DECL_UNKNOWN;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::MainClassInfo::IsInExcludedFolder(const std::string& fileName)
{
  bool exclude = false;
  for(auto folder : this->ignoreFolders)  //
  {
    if(fileName.find(folder.u8string()) != std::string::npos)
    {
      exclude = true;
      break;
    }
  }

  if(exclude) // now check exception files
  {
    for(auto file : this->processFiles)
    {
      if(file.find(fileName) != std::string::npos)
      {
        exclude = false;
        break;
      }
    }
  }

  return exclude;
}

/// @brief check that file code (either Decl or else) is in 'processFolders' bot not in 'ignoreFolders' at the same time
/// @param a_fileName -- file name path
/// @return flag if we need to process decl or function or ignore them
bool kslicer::MainClassInfo::NeedToProcessDeclInFile(const std::string a_fileName) const
{
  bool needInsertToKernels = false;             // do we have to process this declaration to further insert it to GLSL/CL ?
  for(auto folder : this->processFolders)       //
  {
    if(a_fileName.find(folder.u8string()) != std::string::npos)
    {
      needInsertToKernels = true;
      break;
    }
  }

  if(needInsertToKernels)
  {
    for(auto folder : this->ignoreFolders)        // consider ["maypath/AA"] in 'processFolders' and ["maypath/AA/BB"] in 'ignoreFolders'
    {                                             // we should definitely ignore such definitions
      if(a_fileName.find(folder.u8string()) != std::string::npos)
      {
        needInsertToKernels = false;
        break;
      }
    }
  }

  // now process exceptions
  //
  if(needInsertToKernels)
  {
    for(auto file : this->ignoreFiles)
    {
      if(file.find(a_fileName) != std::string::npos)
      {
        needInsertToKernels = false;
        break;
      }
    }
  }
  else if(!needInsertToKernels)
  {
    for(auto file : this->processFiles)
    {
      if(file.find(a_fileName) != std::string::npos)
      {
        needInsertToKernels = true;
        break;
      }
    }
  }

  return needInsertToKernels;
}

struct TypePair
{
  TypePair(){}
  TypePair(const std::string& a_name, const clang::TypeDecl* a_node) : typeName(a_name), node(a_node) {}
  std::string typeName;
  const clang::TypeDecl* node;
  size_t aligment = sizeof(int);
};

void kslicer::MainClassInfo::ProcessMemberTypes(const kslicer::umap<std::string, kslicer::DeclInClass>& a_otherDecls, clang::SourceManager& a_srcMgr,
                                                std::vector<kslicer::DeclInClass>& generalDecls)
{
  const auto& a_members           = this->dataMembers;
  const auto  a_additionalTypes   = this->ExtractTypesFromUsedContainers(a_otherDecls);
  const auto& a_allDataMembers    = this->allDataMembers;

  kslicer::umap<std::string, kslicer::DeclInClass> declsByName;
  for(const auto& decl : generalDecls)
    declsByName[decl.name] = decl;

  auto internalTypes = kslicer::ListPredefinedMathTypes();
  std::queue<TypePair> typesToProcess;

  //////////////////////////////////////////////////////////////////////////////////////////////////////////////
  for(const auto& member : a_members)
  {
    std::string typeName = kslicer::CleanTypeName(member.type);       // TODO: make type clear function
    if(member.pTypeDeclIfRecord != nullptr &&
       declsByName.find(typeName) == declsByName.end() &&
       internalTypes.find(typeName) == internalTypes.end())
    {
      auto pFound = a_otherDecls.find(typeName);
      if(pFound != a_otherDecls.end())
        typesToProcess.push(TypePair(typeName, member.pTypeDeclIfRecord));
    }
  }

  for(auto tn : a_additionalTypes)
  {
    std::string typeName = kslicer::CleanTypeName(tn);
    if(declsByName.find(typeName) == declsByName.end() && internalTypes.find(typeName) == internalTypes.end())
    {
      const clang::TypeDecl* node = nullptr;
      for(auto memb : a_allDataMembers)
      {
        if(!memb.second.isContainer)
          continue;
        auto memberTypeName = kslicer::CleanTypeName(memb.second.containerDataType);
        if(memberTypeName == typeName)
        {
          node = memb.second.pContainerDataTypeDeclIfRecord;
          break;
        }
      }
      if(node != nullptr)
        typesToProcess.push(TypePair(typeName, node));
    }

    const auto pDecl = a_otherDecls.find(typeName);
    if(pDecl != a_otherDecls.end())
      typesToProcess.push(TypePair(typeName, pDecl->second.astNode));
  }
  //////////////////////////////////////////////////////////////////////////////////////////////////////////////

  size_t lastDeclOrder = generalDecls.size() == 0 ? 0 : generalDecls.back().order+1;
  std::vector<kslicer::DeclInClass> auxDecls;

  while(!typesToProcess.empty())
  {
    TypePair elem = typesToProcess.front(); typesToProcess.pop();
    if(declsByName.find(elem.typeName) == declsByName.end())
    {
      kslicer::DeclInClass tdecl;
      tdecl.type      = elem.typeName;
      tdecl.name      = elem.typeName;
      tdecl.srcRange  = elem.node->getSourceRange();
      tdecl.srcHash   = kslicer::GetHashOfSourceRange(tdecl.srcRange);
      tdecl.order     = lastDeclOrder; lastDeclOrder++;
      tdecl.kind      = kslicer::GetKindOfDecl(elem.node);
      tdecl.extracted = true;
      tdecl.astNode   = const_cast<clang::TypeDecl*>(elem.node);
      declsByName[elem.typeName] = tdecl;
      const auto Entry = a_srcMgr.getFileEntryRefForID(a_srcMgr.getFileID(elem.node->getLocation()));
      const std::string fileName    = std::string(Entry->getName());
      const bool        exclude     = IsInExcludedFolder(fileName);
      if(!exclude)
        auxDecls.push_back(tdecl);

      // process all field types
      //
      if(elem.node != nullptr && clang::isa<clang::RecordDecl>(elem.node))
      {
        auto pRecordDecl = clang::dyn_cast<clang::RecordDecl>(elem.node);
        for(auto field : pRecordDecl->fields())
        {
          clang::QualType qt = field->getType();
          const std::string typeName2 = kslicer::CleanTypeName(qt.getAsString());
          auto pRecordType = qt->getAsStructureType();
          if(pRecordType != nullptr && declsByName.find(typeName2) == declsByName.end() && internalTypes.find(typeName2) == internalTypes.end())
            typesToProcess.push(TypePair(typeName2, pRecordType->getDecl()));
        }
      }
    }
  }

  std::reverse_copy(auxDecls.begin(), auxDecls.end(), std::back_inserter(generalDecls));
}

kslicer::umap<std::string, size_t> ListPredefinedAligmentTypes()
{
  kslicer::umap<std::string, size_t> res;
  res["float2"]   = sizeof(float)*2;
  res["float3"]   = sizeof(float)*4;
  res["float4"]   = sizeof(float)*4;
  res["int2"]     = sizeof(int)*2;
  res["int3"]     = sizeof(int)*4;
  res["int4"]     = sizeof(int)*4;
  res["uint2"]    = sizeof(unsigned)*2;
  res["uint3"]    = sizeof(unsigned)*4;
  res["uint4"]    = sizeof(unsigned)*4;
  res["float4x4"] = sizeof(float)*4;
  res["float3x3"] = sizeof(float)*4; // UNTESTED !!!
  res["float2x2"] = sizeof(float)*2; // UNTESTED !!!

  res["vec2"]  = sizeof(float)*2;
  res["vec3"]  = sizeof(float)*4;
  res["vec4"]  = sizeof(float)*4;
  res["ivec2"] = sizeof(int)*2;
  res["ivec3"] = sizeof(int)*4;
  res["ivec4"] = sizeof(int)*4;
  res["uvec2"] = sizeof(unsigned)*2;
  res["uvec3"] = sizeof(unsigned)*4;
  res["uvec4"] = sizeof(unsigned)*4;
  res["mat4"]  = sizeof(float)*4;
  res["mat3"]  = sizeof(float)*4; // UNTESTED !!!
  res["mat2"]  = sizeof(float)*2; // UNTESTED !!!

  return res;
}

kslicer::umap<std::string, size_t> ListForbiddenTypes()
{
  kslicer::umap<std::string, size_t> res;
  res["float3"]   = sizeof(float)*3;
  res["int3"]     = sizeof(int)*3;
  res["uint3"]    = sizeof(unsigned)*4;
  res["float3x3"] = sizeof(float)*3*3; // UNTESTED !!!

  res["vec3"]  = sizeof(float)*4;
  res["ivec3"] = sizeof(int)*4;
  res["uvec3"] = sizeof(unsigned)*4;
  res["mat3"]  = sizeof(float)*3*3; // UNTESTED !!!

  res["char"]    = sizeof(char);
  res["uchar"]   = sizeof(char);
  res["int8_t"]  = sizeof(char);
  res["uint8_t"] = sizeof(char);

  res["short"]    = sizeof(short);
  res["ushort"]   = sizeof(short);
  res["int16_t"]  = sizeof(short);
  res["uint16_t"] = sizeof(short);

  return res;
}


size_t GetBaseAligmentForGLSL(TypePair* pCurrType,
                              const kslicer::umap<std::string, TypePair>& a_typeToProcess,
                              const kslicer::umap<std::string, size_t>& a_endTypes, int a_level)
{
  auto pEndType = a_endTypes.find(pCurrType->typeName);
  if(pEndType != a_endTypes.end())
    return pEndType->second;
  else if(pCurrType->node != nullptr && clang::isa<clang::RecordDecl>(pCurrType->node))
  {
    auto badTypes    = ListForbiddenTypes();
    auto pRecordDecl = clang::dyn_cast<clang::RecordDecl>(pCurrType->node);
    size_t maxAligment = 0;
    for(auto field : pRecordDecl->fields())
    {
      clang::QualType qt = field->getType();
      const std::string typeName2 = kslicer::CleanTypeName(qt.getAsString());

      auto pForbidden = badTypes.find(typeName2);
      if(pForbidden != badTypes.end())
      {
        const std::string varName = field->getNameAsString();
        std::cout << "  [PADDING ALERT]: structure '" << pCurrType->typeName << "' has field '" <<  varName << "' of type '" << typeName2 << "' at level " << a_level+1 << std::endl;
        std::cout << "  [PADDING ALERT]: type '" << typeName2 << "' has different 'size' and 'aligned size' in GLSL which is not possible on the host side in C++" << std::endl;
        std::cout << "  [PADDING ALERT]: we don't allow such types inside structures; please use aligned types inside structures." << std::endl;
      }

      auto pFoundType = a_typeToProcess.find(typeName2);
      TypePair fieldPair(typeName2, pFoundType == a_typeToProcess.end() ? nullptr : pFoundType->second.node);
      size_t fieldAligment = GetBaseAligmentForGLSL(&fieldPair, a_typeToProcess, a_endTypes, a_level+1);
      maxAligment = std::max(maxAligment, fieldAligment);
    }
    return maxAligment;
  }

  return sizeof(int);
}

static inline size_t Padding(size_t a_size, size_t a_alignment)
{
  if (a_size % a_alignment == 0)
    return a_size;
  else
  {
    size_t sizeCut = a_size - (a_size % a_alignment);
    return sizeCut + a_alignment;
  }
}

void kslicer::MainClassInfo::ProcessMemberTypesAligment(std::vector<DataMemberInfo>& a_members,
                                                        const kslicer::umap<std::string, kslicer::DeclInClass>& a_otherDecls,
                                                        const clang::ASTContext& a_astContext)
{
  const auto  a_additionalTypes = this->ExtractTypesFromUsedContainers(a_otherDecls);
  const auto& a_allDataMembers  = this->allDataMembers;

  auto internalTypes = kslicer::ListPredefinedMathTypes();
  auto endTypes      = ListPredefinedAligmentTypes();
  for(auto type : endTypes)
  {
    auto p = internalTypes.find(type.first);
    if(p != internalTypes.end())
      internalTypes.erase(p);
  }

  kslicer::umap<std::string, TypePair> typesToProcess;
  for(const auto& member : a_members)
  {
    std::string typeName = kslicer::CleanTypeName(member.type);
    if(member.pTypeDeclIfRecord != nullptr && internalTypes.find(typeName) == internalTypes.end())
      typesToProcess[typeName] = TypePair(typeName, member.pTypeDeclIfRecord);
  }

  for(auto tn : a_additionalTypes)
  {
    std::string typeName = kslicer::CleanTypeName(tn);
    if(typesToProcess.find(typeName) == typesToProcess.end() && internalTypes.find(typeName) == internalTypes.end())
    {
      const clang::TypeDecl* node = nullptr;
      for(auto memb : a_allDataMembers)
      {
        if(!memb.second.isContainer)
          continue;
        auto memberTypeName = kslicer::CleanTypeName(memb.second.containerDataType);
        if(memberTypeName == typeName)
        {
          node = memb.second.pContainerDataTypeDeclIfRecord;
          break;
        }
      }
      typesToProcess[typeName] = TypePair(typeName, node);  // #TODO: extract pTypeDeclIfRecord for containers data also
    }
  }

  for(auto& type : typesToProcess)
  {
    type.second.aligment = GetBaseAligmentForGLSL(&type.second, typesToProcess, endTypes, 0);
    if(type.second.node == nullptr)
      continue;
    auto clangType = kslicer::GetTypeForDecl(type.second.node);
    if(clangType == nullptr)
      continue;

    auto typeInfo    = a_astContext.getTypeInfo(clangType);
    auto sizeInBytes = typeInfo.Width / 8;
    if(sizeInBytes > 0 && sizeInBytes % type.second.aligment != 0)
    {
      std::cout << "  [PADDING ALERT]: structure '" << type.second.typeName << "' has align of " << type.second.aligment << " and size of " << sizeInBytes << " bytes!" << std::endl;
      std::cout << "  [PADDING ALERT]: structure '" << type.second.typeName << "' has different 'size' and 'aligned size' in GLSL which is not possible on the host side in C++" << std::endl;
      std::cout << "  [PADDING ALERT]: we don't allow such types inside buffers or any other containers; please use aligned types." << std::endl;
    }
  }

  for(auto& member : a_members)
  {
    std::string typeName = kslicer::CleanTypeName(member.type);
    auto p = typesToProcess.find(typeName);
    if(p != typesToProcess.end())
    {
      member.aligmentGLSL       = std::max(p->second.aligment, sizeof(int));
      member.alignedSizeInBytes = Padding(member.sizeInBytes, member.aligmentGLSL);
    }
  }

}

kslicer::uset<std::string> kslicer::MainClassInfo::ExtractTypesFromUsedContainers(const kslicer::umap<std::string, kslicer::DeclInClass>& a_otherDecls)
{
  kslicer::uset<std::string> res;
  for(const auto& k : this->kernels) // fix this flag for members that were used in member functions but not in kernels directly
  {
    for(const auto& c : k.second.usedContainers)
    {
      auto pFound = this->allDataMembers.find(c.second.name);
      if(pFound != this->allDataMembers.end())
      {
        std::string typeForSeek = kslicer::CleanTypeName(pFound->second.containerDataType);
        auto pFoundTypeDecl = a_otherDecls.find(typeForSeek);
        if(pFoundTypeDecl != a_otherDecls.end() && pFound->second.containerType != "shared_ptr" &&  pFound->second.containerType != "unique_ptr")
          res.insert(pFound->second.containerDataType);
      }
    }

    for(const auto& c : k.second.args)
    {
      if(c.IsPointer())
      {
        std::string structName = c.type;
        ReplaceFirst(structName, "struct ", "");
        ReplaceFirst(structName, "*", "");
        while(ReplaceFirst(structName, " ", ""))
          ;
        auto p = a_otherDecls.find(structName);
        if(p != a_otherDecls.end())
          res.insert(structName);
      }
      else if(c.isContainer) // (!!!) Untested branch!
      {
        std::string structName = kslicer::CleanTypeName(c.containerDataType);
        auto p = a_otherDecls.find(structName);
          if(p != a_otherDecls.end())
            res.insert(structName);
      }
      else
      {
        std::string structName = kslicer::CleanTypeName(c.type);
        auto p = a_otherDecls.find(structName);
        if(p != a_otherDecls.end())
          res.insert(structName);
      }
    }

  }
  return res;
}

static kslicer::uset<std::string> ListPredefinedMacro()
{
  kslicer::uset<std::string> predefined;
  predefined.insert("TINYSTL_NEW_H");
  predefined.insert("stderr");
  predefined.insert("TINYSTL_BUFFER_H");
  predefined.insert("UINT_LEAST32_MAX");
  predefined.insert("UINT_LEAST64_MAX");
  predefined.insert("STD_LIMITS_H");
  predefined.insert("TINYSTL_ARRAY_H");
  predefined.insert("TINYSTL_STDDEF_H");
  predefined.insert("NULL");
  predefined.insert("STD_CMATH_H");
  predefined.insert("uniform");
  predefined.insert("varying");
  predefined.insert("LITE_MATH_G");
  predefined.insert("PUGIXML_NO_EXCEPTIONS");
  predefined.insert("KERNEL_SLICER");
  predefined.insert("STR_CPP11_OR_HIGHER");
  predefined.insert("STD_CSTDINT_H");
  predefined.insert("unix");
  predefined.insert("linux");
  predefined.insert("STD_STRING_HEADER");
  predefined.insert("STD_CSTRING_H");
  predefined.insert("INT16_MIN");
  predefined.insert("INT8_MIN");
  predefined.insert("INT8_MAX");
  predefined.insert("INT64_MIN");
  predefined.insert("INT32_MIN");
  predefined.insert("UINT16_MAX");
  predefined.insert("CVEX_ALIGNED");
  predefined.insert("UINT8_MAX");
  predefined.insert("INT64_MAX");
  predefined.insert("INT32_MAX");
  predefined.insert("INT16_MAX");
  predefined.insert("INT_LEAST8_MIN");
  predefined.insert("UINT64_MAX");
  predefined.insert("UINT32_MAX");
  predefined.insert("MIN");
  predefined.insert("STR_VERSION");
  predefined.insert("INT_LEAST16_MAX");
  predefined.insert("ABS");
  predefined.insert("STR_ALLOC");
  predefined.insert("INT_LEAST8_MAX");
  predefined.insert("INT_LEAST64_MIN");
  predefined.insert("INT_LEAST32_MIN");
  predefined.insert("STR_DEFSTRCAP");
  predefined.insert("INT_LEAST16_MIN");
  predefined.insert("MAX");
  predefined.insert("UINT_LEAST16_MAX");
  predefined.insert("UINT_LEAST8_MAX");
  predefined.insert("INT_LEAST64_MAX");
  predefined.insert("INT_LEAST32_MAX");
  predefined.insert("TINYSTL_TRY_POD_OPTIMIZATION");
  predefined.insert("TINYSTL_TRAITS_H");
  predefined.insert("stdout");
  predefined.insert("stdin");
  predefined.insert("TINYSTL_ALLOCATOR_H");
  predefined.insert("TINYSTL_VECTOR_H");
  predefined.insert("TINYSTL_ALLOCATOR");
  predefined.insert("KSLICER_DATA_SIZE");
  predefined.insert("MAKE_QUOTE");
  predefined.insert("MAKE_QUOTE_IMPL_");
  predefined.insert("CFLOAT_GUARDIAN");
  return predefined;
}


std::vector<std::string> kslicer::ExtractDefines(const clang::CompilerInstance& a_compiler)
{
  auto predefined = ListPredefinedMacro();

  // preprocessor stores macros in a hash map with pointer keys, so its order changes from run to run;
  // collect definitions with their source locations and sort them in the order of the source code
  std::vector< std::tuple<clang::SourceLocation, std::string, std::string> > found;
  found.reserve(32);
  for(auto macro = a_compiler.getPreprocessor().macro_begin(); macro != a_compiler.getPreprocessor().macro_end(); macro++) {
    auto first = macro->first;
    std::string name = first->getNameStart();
    if(first->hasMacroDefinition() && (first->isReserved(a_compiler.getLangOpts()) == clang::ReservedIdentifierStatus::NotReserved)) {
      if(!first->isPoisoned()) {
        if(predefined.find(name) == predefined.end()) {

          const clang::MacroDirective* MD = a_compiler.getPreprocessor().getLocalMacroDirective(first);
          const clang::MacroInfo*      MI = MD->getMacroInfo();
          
          // standard macros from TINYSTL which are defined in shader headers in a different way
          if(name == "INFINITY")
          {
            const std::string fileName = std::string(a_compiler.getSourceManager().getFilename(MI->getDefinitionLoc()));
            if(fileName.find("TINYSTL") != std::string::npos)
              continue;
          }

          std::stringstream strout;
          strout << "#define " << name.c_str() << " ";
          for (const auto &T : MI->tokens()) {
            std::string temp = a_compiler.getPreprocessor().getSpelling(T);
            strout << temp.c_str();
          }

          found.push_back(std::make_tuple(MI->getDefinitionLoc(), name, strout.str()));
        }
      }
    }
  }

  const clang::SourceManager& sm = a_compiler.getSourceManager();
  std::sort(found.begin(), found.end(), [&sm](const auto& a, const auto& b) 
  { 
    const clang::SourceLocation locA = std::get<0>(a);
    const clang::SourceLocation locB = std::get<0>(b);
    if(locA.isValid() != locB.isValid())
      return locB.isValid();
    if(locA.isValid() && locA != locB)
      return sm.isBeforeInTranslationUnit(locA, locB);
    return std::get<1>(a) < std::get<1>(b);
  });

  std::vector<std::string> res;
  res.reserve(found.size());
  for(const auto& f : found)
    res.push_back(std::get<2>(f));

  return res;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::NodesMarker::VisitStmt(clang::Stmt* expr)
{
  auto hash = kslicer::GetHashOfSourceRange(expr->getSourceRange());
  m_rewrittenNodes.insert(hash);
  return true;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

class KernelExtractor : public clang::RecursiveASTVisitor<KernelExtractor>
{
public:

  KernelExtractor(int a_loopDepth, const clang::CompilerInstance& a_compiler) :  m_targetDepth(a_loopDepth), m_compiler(a_compiler), m_sm(a_compiler.getSourceManager()) {}
  
  bool VisitForStmt(clang::ForStmt* forLoop)
  {
    if(forLoop == nullptr)
      return true;
    
    //m_targetNodes.beforeLoop = m_lastVisitedStmt; // does not works

    m_currVisited++;
    if(m_currVisited == m_targetDepth)
    {
      m_targetNodes.loopStart  = forLoop->getInit();
      m_targetNodes.loopStride = forLoop->getInc();
      m_targetNodes.loopSize   = forLoop->getCond(); 
      m_targetNodes.loopBody   = forLoop->getBody();
      MarkVisited(forLoop);
    }

    return true;
  }

  bool VisitStmt(clang::Stmt* stmt)
  {
    if(stmt == nullptr)
      return true;

    const auto exprHash = kslicer::GetHashOfSourceRange(stmt->getSourceRange());
    if(m_visitedNodes.find(exprHash) != m_visitedNodes.end()) // ignore statements inside loop
      return true;                                            // which was marked with 'm_visitedNodes'
    
    if(clang::isa<clang::ForStmt>(stmt) || clang::isa<clang::CompoundStmt>(stmt)) // do we actually need this?
      return true;

    m_lastVisitedStmt = stmt;
    //if(m_targetNodes.loopBody != nullptr && m_targetNodes.afterLoop == nullptr) // does not works
    //{
    //  m_targetNodes.afterLoop = stmt;
    //}
    return true;
  }

  bool VisitCompoundStmt(clang::CompoundStmt* stmt) { return true; } // ignore CompoundStmt-s

  kslicer::KernelNodes m_targetNodes;

  void MarkVisited(const clang::Stmt* currNode)
  {
    kslicer::NodesMarker rv(m_visitedNodes); 
    rv.TraverseStmt(const_cast<clang::Stmt*>(currNode));
  }

private:
  int m_targetDepth = 1;
  int m_currVisited = 0;
  const clang::CompilerInstance& m_compiler;
  const clang::SourceManager&    m_sm;

  kslicer::uset<uint64_t>   m_visitedNodes;
  clang::Stmt*                   m_lastVisitedStmt = nullptr;
};

kslicer::KernelNodes kslicer::ExtractKernelForLoops(const clang::Stmt* kernelBody, int a_loopsNumber, const clang::CompilerInstance& a_compiler)
{ 
  KernelExtractor extractor(a_loopsNumber, a_compiler);
  extractor.TraverseStmt(const_cast<clang::Stmt*>(kernelBody));
  return extractor.m_targetNodes;
}
