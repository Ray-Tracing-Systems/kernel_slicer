#include "kslicer.h"
#include "class_gen.h"
#include "extractor.h"
#include "ast_matchers.h"

#include <sstream>
#include <algorithm>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

kslicer::MainClassInfo::MList kslicer::MainClassInfo::ListMatchers_CF(const std::string& mainFuncName)
{
  std::vector<clang::ast_matchers::StatementMatcher> list;
  list.push_back(kslicer::MakeMatch_LocalVarOfMethod(mainFuncName));
  list.push_back(kslicer::MakeMatch_MemberVarOfMethod(mainFuncName));
  list.push_back(kslicer::MakeMatch_MethodCallFromMethod(mainFuncName));
  list.push_back(kslicer::MakeMatch_SingleForLoopInsideFunction(mainFuncName));
  list.push_back(kslicer::MakeMatch_IfInsideForLoopInsideFunction(mainFuncName));
  list.push_back(kslicer::MakeMatch_FunctionCallInsideForLoopInsideFunction(mainFuncName));
  list.push_back(kslicer::MakeMatch_IfReturnFromFunction(mainFuncName));
  return list;
}

kslicer::MainClassInfo::MHandlerCFPtr kslicer::MainClassInfo::MatcherHandler_CF(kslicer::MainFuncInfo& a_mainFuncRef, const clang::CompilerInstance& a_compiler)
{
  return std::move(std::make_unique<kslicer::MainFuncAnalyzerRT>(std::cout, *this, a_compiler.getASTContext(), a_mainFuncRef));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


kslicer::MainClassInfo::MList kslicer::MainClassInfo::ListMatchers_KF(const KernelInfo& a_kernel)
{
  const std::string& a_kernelName = a_kernel.FuncName(); // parts of kernel with several loops have the same function
  std::vector<clang::ast_matchers::StatementMatcher> list;
  list.push_back(kslicer::MakeMatch_MemberVarOfMethod(a_kernelName));
  list.push_back(kslicer::MakeMatch_FunctionCallFromFunction(a_kernelName));
  if(a_kernel.pattern == kslicer::PATTERN_TP::PATTERN_IPV && a_kernel.gpStage == kslicer::GP_STAGE::NONE) // shaders of graphics pipeline have no thread loops
  {
    list.push_back(kslicer::MakeMatch_ForLoopInsideFunction(a_kernelName));
    list.push_back(kslicer::MakeMatch_BeforeForLoopInsideFunction(a_kernelName));
  }
  return list;
}

static bool areSameVariable(const clang::ValueDecl *First, const clang::ValueDecl *Second) 
{
  return First && Second && First->getCanonicalDecl() == Second->getCanonicalDecl();
}


class LoopHandlerInsideKernelsIPV : public kslicer::UsedCodeFilter
{
public:
  explicit LoopHandlerInsideKernelsIPV(std::ostream& s, kslicer::MainClassInfo& a_allInfo, kslicer::KernelInfo* a_currKernel, const clang::CompilerInstance& a_compiler) : 
                                       UsedCodeFilter(s, a_allInfo, a_currKernel, a_compiler)
  {
    m_maxNesting = a_allInfo.GetKernelDim(*a_currKernel);
    a_currKernel->loopIters.clear(); 
  } 

  std::string GetStrideText(const clang::Expr* a_expr)
  {
    if(clang::isa<clang::UnaryOperator>(a_expr))
    {  
      auto uop = clang::dyn_cast<clang::UnaryOperator>(a_expr);
      std::string opStr = std::string(uop->getOpcodeStr(uop->getOpcode()));
      if(opStr == "--")
        return "(-1)";
      else
        return "1";
    }
    //#TODO: process += and -= expressinons, but first we must fix ast matchers for that 
    return "1";
  }

  bool FromThisClass(const clang::FunctionDecl* func_decl, int& classOrder)
  {
    bool fromThisClass = true;
    if(func_decl->getNameAsString() == currKernel->FuncName() && clang::isa<clang::CXXMethodDecl>(func_decl))
    {
      const clang::CXXMethodDecl* method      = clang::dyn_cast<clang::CXXMethodDecl>(func_decl);
      const clang::CXXRecordDecl* parentClass = method->getParent();
      std::string className = parentClass->getNameAsString();
      auto pFound = m_allInfo.mainClassNames.find(className);
      fromThisClass = (pFound != m_allInfo.mainClassNames.end()); //  (className == m_mainClassName);
      if(fromThisClass)
        classOrder = pFound->second;
    }

    return fromThisClass;
  }

  void run(clang::ast_matchers::MatchFinder::MatchResult const & result) override
  {
    using namespace clang;
    const FunctionDecl* func_decl = result.Nodes.getNodeAs<FunctionDecl>("targetFunction");
    const ForStmt*      forLoop   = result.Nodes.getNodeAs<ForStmt>("loop");
    const CompoundStmt* loopOutsidesInit  = result.Nodes.getNodeAs<CompoundStmt>("loopInitCode");

    //clang::SourceManager& srcMgr(const_cast<clang::SourceManager &>(result.Context->getSourceManager()));

    const clang::SourceManager& toolSM = *result.SourceManager;           // ranges of this AST are converted to the main compiler AST
    const clang::SourceManager& mainSM = m_compiler.getSourceManager();
    auto ToMain = [&](clang::SourceRange a_range) { return kslicer::RemapRange(a_range, toolSM, mainSM); };

    if(forLoop && func_decl)
    {
      const clang::VarDecl* initVar = result.Nodes.getNodeAs<clang::VarDecl>("initVar");
      const clang::VarDecl* condVar = result.Nodes.getNodeAs<clang::VarDecl>("condVar");
      const clang::VarDecl* incVar  = result.Nodes.getNodeAs<clang::VarDecl>("incVar");
      const clang::Expr*    loopSZ  = result.Nodes.getNodeAs<clang::Expr>   ("loopSize");
      
      const bool sameInitAndCond = areSameVariable(initVar,condVar);
      const bool sameInitAndInc  = areSameVariable(initVar, incVar);

      //std::string debugInitVar = kslicer::GetRangeSourceCode(initVar->getSourceRange(), m_compiler);
      //std::string debugCondVar = kslicer::GetRangeSourceCode(condVar->getSourceRange(), m_compiler);
      //std::string debugIncVar  = kslicer::GetRangeSourceCode(incVar->getSourceRange(), m_compiler);
      //std::string debugForExp  = kslicer::GetRangeSourceCode(forLoop->getSourceRange(), m_compiler);

      const bool partOfKernel = (currKernel->partsNum > 1);  // kernel with several loops: take only loops of this part
      const clang::SourceRange forRange = ToMain(forLoop->getSourceRange());
      const bool inThisPart   = !partOfKernel || (currKernel->partLoopRange.getBegin() <= forRange.getBegin() && forRange.getEnd() <= currKernel->partLoopRange.getEnd());

      if(sameInitAndCond && sameInitAndInc && loopSZ && inThisPart)
      {
        std::string name = initVar->getNameAsString();
        //std::string debugText = kslicer::GetRangeSourceCode(forLoop->getBody()->getSourceRange(), m_compiler);
        
        int classOrder = 0;
        bool fromThisClass = FromThisClass(func_decl, classOrder);
        if(classOrder > currKernel->loopInsidesOrder) // found loop in derived already, skip base
          fromThisClass = false;
        else if(classOrder < currKernel->loopInsidesOrder) // override all loops by this (derived)
          currKernel->loopIters.clear();

        //std::cout << "  [LoopHandlerIPV]: Variable name is: " << name.c_str() << std::endl;
        if(fromThisClass && currKernel->loopIters.size() < m_maxNesting)
        {
          const clang::QualType qt = initVar->getType();
          kslicer::KernelInfo::LoopIter tidArg;
          tidArg.name        = initVar->getNameAsString();
          tidArg.type        = qt.getAsString();
          
          tidArg.sizeText    = kslicer::GetRangeSourceCode(ToMain(loopSZ->getSourceRange()), m_compiler);
          tidArg.startText   = kslicer::GetRangeSourceCode(ToMain(initVar->getAnyInitializer()->getSourceRange()), m_compiler); 
          tidArg.strideText  = GetStrideText(forLoop->getInc()); //kslicer::GetRangeSourceCode(forLoop->getInc()->getSourceRange(), m_compiler);
          tidArg.condTextOriginal = kslicer::GetRangeSourceCode(ToMain(forLoop->getCond()->getSourceRange()), m_compiler);
          tidArg.iterTextOriginal = kslicer::GetRangeSourceCode(ToMain(forLoop->getInc()->getSourceRange()), m_compiler);
          //tidArg.startRange  = initVar->getAnyInitializer()->getSourceRange(); // seems does not works
          //tidArg.sizeRange   = loopSZ->getSourceRange();                       // seems does not works
          //tidArg.strideRange = forLoop->getInc()->getSourceRange();            // seems does not works
          //tidArg.startNode   = initVar->getAnyInitializer();                   // seems does not works
          //tidArg.sizeNode    = loopSZ;                                         // seems does not works
          //tidArg.strideNode  = forLoop->getInc();                              // seems does not works
         
          tidArg.loopNesting = uint32_t(currKernel->loopIters.size());
          currKernel->loopIters.push_back(tidArg);

          currKernel->loopInsides = ToMain(forLoop->getBody()->getSourceRange());
          currKernel->loopInsidesOrder = classOrder;
        }
      }
    }
    else if(loopOutsidesInit && func_decl && currKernel->partsNum > 1)
    {
      int classOrder = 0;
      if(func_decl->getBody() == loopOutsidesInit && FromThisClass(func_decl, classOrder) && classOrder <= currKernel->loopOutsidesInitOrder)
        ProcessPartOfKernel(loopOutsidesInit, classOrder, *result.Context);
    }
    else if(loopOutsidesInit && func_decl)
    {
      int classOrder = 0;
      bool fromThisClass = FromThisClass(func_decl, classOrder);
      if(classOrder > currKernel->loopOutsidesInitOrder)
        fromThisClass = false;
      
      if(fromThisClass)
      {
        currKernel->loopOutsidesInit      = ToMain(loopOutsidesInit->getSourceRange());
        currKernel->loopOutsidesInitOrder = classOrder;

        auto debugText = kslicer::GetRangeSourceCode(currKernel->loopOutsidesInit, m_compiler);
        //std::cout << "debugText = " << debugText.c_str() << std::endl;
        clang::SourceLocation endOfInit = currKernel->loopOutsidesInit.getEnd();
        currKernel->localVarsInUBO.clear();
        const std::string kernelShortName = m_allInfo.RemoveKernelPrefix(currKernel->FuncName());
        auto p = loopOutsidesInit->body_begin();
        for(; p != loopOutsidesInit->body_end(); ++p)
        {
          const Stmt* expr = *p; 
          if(isa<ForStmt>(expr))                       // TODO: CHECK THIS IS EXACTLY THE 'for' WE NEED! HOW?
            break;                                     // TODO: REMEMBER 'for' LOCATION IN SOME VARIABLE AND IGNORE OTHER 'fors' INSIDE 'if(forLoop && func_decl)'        
          endOfInit = ToMain(expr->getSourceRange()).getEnd(); // TODO: WHICH ARE NOT INSIDE THIS FOR AND NOT THIS FOR ITSELF.
          
          if(auto pDeclStmt = dyn_cast<DeclStmt>(expr)) // variables declared before the loop are shared by all threads, so we put them to UBO
          {
            for(const Decl* pDecl : pDeclStmt->decls())
            {
              auto pVar = dyn_cast<VarDecl>(pDecl);
              if(pVar == nullptr || pVar->isStaticLocal())
                continue;
              kslicer::KernelInfo::LocalVarInUBO var;
              var.name        = pVar->getNameAsString();
              var.uboName     = kernelShortName + "_" + var.name;
              var.declLoc     = kslicer::RemapLocation(pVar->getLocation(), toolSM, mainSM);
              const clang::QualType qt = pVar->getType().getUnqualifiedType();
              const auto kind = kslicer::GetKindOfType(qt);
              var.typeName    = qt.getAsString();
              var.isSupported = !qt->isPointerType() && !qt->isReferenceType() && !qt->isIncompleteType() && (kind == kslicer::DATA_KIND::KIND_POD || kind == kslicer::DATA_KIND::KIND_UNKNOWN);
              var.sizeInBytes = var.isSupported ? size_t(result.Context->getTypeSizeInChars(qt).getQuantity()) : 0;
              currKernel->localVarsInUBO.push_back(var);
            }
          }
        }

        currKernel->hasInitPass = (currKernel->loopOutsidesInit.getEnd() != endOfInit);
        currKernel->loopOutsidesInit.setEnd(endOfInit);
      
        ++p;
        if(p != loopOutsidesInit->body_end())
        {
          const Stmt* beginOfEnd = *p;
          const auto range = ToMain(beginOfEnd->getSourceRange());
          const auto begin = range.getBegin();
          currKernel->loopOutsidesFinish.setBegin(begin);
          p = loopOutsidesInit->body_end(); --p;
          const Stmt* endOfFinish = *p;
          currKernel->loopOutsidesFinish.setEnd(ToMain(endOfFinish->getSourceRange()).getEnd());
          currKernel->hasFinishPassSelf = (currKernel->loopOutsidesFinish.getBegin() != currKernel->loopOutsidesFinish.getEnd());
          //auto debugMeTail = kslicer::GetRangeSourceCode(currKernel->loopOutsidesFinish, m_compiler);
          //std::cout << "debugMeTail = " << debugMeTail.c_str() << std::endl;
        }
      }
    }
    else
      UsedCodeFilter::run(result);

    return;
  }  // run


  uint32_t m_maxNesting = 0;

  void AddLocalVars(const clang::DeclStmt* pDeclStmt, clang::ASTContext& a_ctx)
  {
    const std::string kernelShortName = m_allInfo.RemoveKernelPrefix(currKernel->FuncName());
    for(const clang::Decl* pDecl : pDeclStmt->decls())
    {
      auto pVar = clang::dyn_cast<clang::VarDecl>(pDecl);
      if(pVar == nullptr || pVar->isStaticLocal())
        continue;
      kslicer::KernelInfo::LocalVarInUBO var;
      var.name        = pVar->getNameAsString();
      var.uboName     = kernelShortName + "_" + var.name;
      var.declLoc     = kslicer::RemapLocation(pVar->getLocation(), a_ctx.getSourceManager(), m_compiler.getSourceManager());
      const clang::QualType qt = pVar->getType().getUnqualifiedType();
      const auto kind = kslicer::GetKindOfType(qt);
      var.typeName    = qt.getAsString();
      var.isSupported = !qt->isPointerType() && !qt->isReferenceType() && !qt->isIncompleteType() && (kind == kslicer::DATA_KIND::KIND_POD || kind == kslicer::DATA_KIND::KIND_UNKNOWN);
      var.sizeInBytes = var.isSupported ? size_t(a_ctx.getTypeSizeInChars(qt).getQuantity()) : 0;
      currKernel->localVarsInUBO.push_back(var);
    }
  }

  // part #i of kernel with several top level loops: 'init' is the code between loop #(i-1) and loop #i, 'finish' is the code after the last loop
  //
  void ProcessPartOfKernel(const clang::CompoundStmt* a_body, int a_classOrder, clang::ASTContext& a_ctx)
  {
    using namespace clang;
    currKernel->loopOutsidesInitOrder = a_classOrder;
    currKernel->localVarsInUBO.clear();
    currKernel->hasInitPass       = false;
    currKernel->hasFinishPassSelf = false;
    currKernel->loopOutsidesInit   = SourceRange();
    currKernel->loopOutsidesFinish = SourceRange();

    std::vector<const Stmt*> statements(a_body->body_begin(), a_body->body_end());
    std::vector<size_t> loopIds;
    for(size_t i=0; i<statements.size(); i++)
    {
      if(isa<ForStmt>(statements[i]))
        loopIds.push_back(i);
      else if(auto pDeclStmt = dyn_cast<DeclStmt>(statements[i])) // variables of single-threaded parts are shared by all threads, so we put them to UBO
        AddLocalVars(pDeclStmt, a_ctx);
    }
    if(currKernel->partIndex >= loopIds.size())
      return;

    const size_t loopId  = loopIds[currKernel->partIndex];
    const size_t initBeg = (currKernel->partIndex == 0) ? 0 : loopIds[currKernel->partIndex-1] + 1;
    if(initBeg < loopId)
    {
      currKernel->hasInitPass = true;
      const SourceLocation begin = (currKernel->partIndex == 0) ? a_body->getLBracLoc() : statements[initBeg]->getBeginLoc(); // 'init' code of part #0 begins with '{' as for usual kernels
      currKernel->loopOutsidesInit = kslicer::RemapRange(SourceRange(begin, statements[loopId-1]->getEndLoc()), a_ctx.getSourceManager(), m_compiler.getSourceManager());
    }

    const bool isLastPart = (currKernel->partIndex + 1 == loopIds.size());
    if(isLastPart && loopId + 1 < statements.size())
    {
      currKernel->hasFinishPassSelf  = true;
      currKernel->loopOutsidesFinish = kslicer::RemapRange(SourceRange(statements[loopId+1]->getBeginLoc(), statements.back()->getEndLoc()), a_ctx.getSourceManager(), m_compiler.getSourceManager());
    }
  }
};


kslicer::MainClassInfo::MHandlerKFPtr kslicer::MainClassInfo::MatcherHandler_KF(KernelInfo& kernel, const clang::CompilerInstance& a_compile)
{
  if(kernel.pattern == kslicer::PATTERN_TP::PATTERN_IPV)
    return std::move(std::make_unique<LoopHandlerInsideKernelsIPV>(std::cout, *this, &kernel, a_compile));
  else if(kernel.pattern == kslicer::PATTERN_TP::PATTERN_RTV)
    return std::move(std::make_unique<kslicer::UsedCodeFilter>(std::cout, *this, &kernel, a_compile));
  else
    return nullptr;
}

void kslicer::MainClassInfo::VisitAndPrepare_KF(KernelInfo& a_funcInfo, const clang::CompilerInstance& compiler)
{
  // (1) run visitor for basic kernel info
  //
  Rewriter rewrite2;
  rewrite2.setSourceMgr(compiler.getSourceManager(), compiler.getLangOpts());

  auto pVisitor = std::make_shared<KernelInfoVisitor>(rewrite2, compiler, this, a_funcInfo);
  pVisitor->TraverseDecl(const_cast<clang::CXXMethodDecl*>(a_funcInfo.astNode));

  // (2) analize all buffers and input containers for shader features and e.t.c
  //
  ShaderFeatures accessShaderFeatures;
  for(const auto& arg : a_funcInfo.args) {
    if(arg.isContainer || arg.IsPointer()) {
      //std::cout << "arg.type = " << arg.type << std::endl;
      accessShaderFeatures = accessShaderFeatures || kslicer::GetUsedShaderFeaturesFromTypeName(arg.type);
    }
  }

  for(const auto& cont : a_funcInfo.usedContainers) {
    //std::cout << "cont.second.type = " << cont.second.type.c_str() << std::endl; 
    accessShaderFeatures = accessShaderFeatures || kslicer::GetUsedShaderFeaturesFromTypeName(cont.second.type);
  }

  a_funcInfo.shaderFeatures = a_funcInfo.shaderFeatures || accessShaderFeatures;
  if(accessShaderFeatures.useByteType)
    a_funcInfo.shaderFeatures.use8BitStorage = true;

  // (3) analyze data layout of all buffers (including fields of structures) to request 8/16 bit storage features
  //
  ShaderFeatures storageFeatures;
  if(a_funcInfo.astNode != nullptr)
  {
    for(const clang::ParmVarDecl* param : a_funcInfo.astNode->parameters())
    {
      const clang::QualType qt = param->getType();
      if(qt->isPointerType())
        storageFeatures = storageFeatures || kslicer::GetStorageFeaturesFromType(qt->getPointeeType());
    }
  }

  for(const auto& cont : a_funcInfo.usedContainers)
  {
    auto pMember = allDataMembers.find(cont.second.name);
    if(pMember != allDataMembers.end())
      storageFeatures = storageFeatures || kslicer::GetStorageFeaturesFromDataMember(pMember->second);
  }

  for(const auto& memberName : a_funcInfo.usedMembers) // plain members are placed in UBO
  {
    auto pMember = allDataMembers.find(memberName);
    if(pMember != allDataMembers.end() && !pMember->second.isContainer)
      storageFeatures = storageFeatures || kslicer::GetStorageFeaturesFromDataMember(pMember->second);
  }

  a_funcInfo.shaderFeatures = a_funcInfo.shaderFeatures || storageFeatures; // 8/16 bit storage and 8/16 bit types which are loaded from such buffers
}

