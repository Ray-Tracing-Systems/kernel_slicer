#include "kslicer.h"
#include "template_rendering.h"
#include <algorithm>

#ifdef _WIN32
  #include <sys/types.h>
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////


void kslicer::CudaRewriter::Init()
{ 
  m_funReplacements.clear();
  m_funReplacements["atomicAdd"] = "InterlockedAdd";
  m_funReplacements["AtomicAdd"] = "InterlockedAdd";
}

std::string kslicer::CudaRewriter::RewriteStdVectorTypeStr(const std::string& a_str) const
{
  const bool isConst  = (a_str.find("const") != std::string::npos);
  std::string copy = a_str;
  ReplaceFirst(copy, "const ", "");
  while(ReplaceFirst(copy, " ", ""));

  auto sFeatures2 = kslicer::GetUsedShaderFeaturesFromTypeName(a_str);
  sFeatures = sFeatures || sFeatures2;

  std::string resStr;
  std::string typeStr = kslicer::CleanTypeName(a_str);

  if(typeStr.size() > 0 && typeStr[typeStr.size()-1] == ' ')
    typeStr = typeStr.substr(0, typeStr.size()-1);

  if(typeStr.size() > 0 && typeStr[0] == ' ')
    typeStr = typeStr.substr(1, typeStr.size()-1);

  auto p = m_typesReplacement.find(typeStr);
  if(p == m_typesReplacement.end())
    resStr = typeStr;
  else
    resStr = p->second;

  if(isConst)
    resStr = std::string("const ") + resStr;

  return resStr;
}

// process arrays: 'float[3] data' --> 'float data[3]' 
std::string kslicer::CudaRewriter::RewriteStdVectorTypeStr(const std::string& a_typeName, std::string& varName) const
{
  auto typeNameR = a_typeName;
  auto posArrayBegin = typeNameR.find("[");
  auto posArrayEnd   = typeNameR.find("]");
  if(posArrayBegin != std::string::npos && posArrayEnd != std::string::npos)
  {
    varName   = varName + typeNameR.substr(posArrayBegin, posArrayEnd-posArrayBegin+1);
    typeNameR = typeNameR.substr(0, posArrayBegin);
  }

  return RewriteStdVectorTypeStr(typeNameR);
}

std::string kslicer::CudaRewriter::RewriteFuncDecl(clang::FunctionDecl* fDecl)
{
  std::string retT   = RewriteStdVectorTypeStr(fDecl->getReturnType().getAsString());
  std::string fname  = fDecl->getNameInfo().getName().getAsString();

  if(m_pCurrFuncInfo != nullptr && m_pCurrFuncInfo->hasPrefix)          // alter function name if it has any prefix
  { 
    if(fname.find(m_pCurrFuncInfo->prefixName) == std::string::npos)
      fname = m_pCurrFuncInfo->prefixName + "_" + fname;
  }
  else if(m_pCurrFuncInfo != nullptr && m_pCurrFuncInfo->name != fname) // alter function name if was changed
    fname = m_pCurrFuncInfo->name;

  std::string result = retT + " " + fname + "(";

  for(uint32_t i=0; i < fDecl->getNumParams(); i++)
  {
    const clang::ParmVarDecl* pParam  = fDecl->getParamDecl(i);
    const clang::QualType typeOfParam =	pParam->getType();
    std::string typeStr = typeOfParam.getAsString();
    if(typeOfParam->isPointerType())
      typeStr += "*";
    else if(typeOfParam->isReferenceType())
      typeStr += "&";
    
    result += RewriteStdVectorTypeStr(typeStr) + " " + pParam->getNameAsString();
    if(i!=fDecl->getNumParams()-1)
      result += ", ";
  }

  return result + ") ";
}

bool kslicer::CudaRewriter::NeedsVectorTypeRewrite(const std::string& a_str) // TODO: make this implementation more smart, bad implementation actually!
{
  std::string typeStr = kslicer::CleanTypeName(a_str);
  return (m_typesReplacement.find(typeStr) != m_typesReplacement.end());
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::CudaRewriter::VisitFunctionDecl_Impl(clang::FunctionDecl* fDecl)        
{
  return FunctionRewriter2::VisitFunctionDecl_Impl(fDecl); 
}

bool kslicer::CudaRewriter::VisitCXXMethodDecl_Impl(clang::CXXMethodDecl* fDecl)      
{ 
  return true; 
}

bool kslicer::CudaRewriter::RewriteHashMapIteratorAccess(clang::MemberExpr* expr)
{
  if(!WasNotRewrittenYet(expr))
    return false;

  auto arrow = clang::dyn_cast<clang::CXXOperatorCallExpr>(expr->getBase()->IgnoreImpCasts());
  if(arrow == nullptr || arrow->getOperator() != clang::OO_Arrow || arrow->getNumArgs() != 1 || !kslicer::IsHashMapIteratorType(arrow->getArg(0)->getType()))
    return false;

  const std::string member = expr->getMemberDecl()->getNameAsString();
  if(member != "first" && member != "second")
    return false;

  // the iterator is a pointer to slot {X second; Key key;}, the key is stored as 'key ^ sentinel'
  ReplaceText(expr->getSourceRange(), RecursiveRewrite(arrow->getArg(0)) + "->" + member + ((member == "first") ? "()" : ""));
  MarkRewritten(expr);
  return true;
}

/// 'm_hist[key] += v', 'm_hist[key]++', ... (also 'm_items[key].val.x += v'): kernels of CUDA run in parallel, the update is atomic
///
bool kslicer::CudaRewriter::RewriteHashMapAtomicAdd(const clang::Expr* a_wholeExpr, const clang::Expr* a_lhs, const std::string& a_value)
{
  if(!WasNotRewrittenYet(a_wholeExpr))
    return false;

  const std::string typeName = a_lhs->getType().getNonReferenceType().getCanonicalType().getUnqualifiedType().getAsString();
  if(typeName != "int" && typeName != "unsigned int" && typeName != "float")
  {
    kslicer::PrintError("atomic update of std::unordered_map value is supported only for 'int', 'uint' and 'float', but not for '" + typeName + "'",
                        a_wholeExpr->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }

  const std::string lhsText  = RecursiveRewrite(a_lhs);
  const std::string valText  = "static_cast<" + typeName + ">(" + a_value + ")";
  const std::string callText = "atomicAdd(&(" + lhsText + "), " + valText + ")"; // returns the old value

  bool returnOld = false;
  if(auto unary = clang::dyn_cast<clang::UnaryOperator>(a_wholeExpr))
    returnOld = unary->isPostfix();

  if(!kslicer::IsHashMapExprValueUsed(a_wholeExpr, m_compiler.getASTContext()) || returnOld)
    ReplaceText(a_wholeExpr->getSourceRange(), callText);
  else
    ReplaceText(a_wholeExpr->getSourceRange(), "(" + callText + " + " + valText + ")"); // the new value
  MarkRewritten(a_wholeExpr);
  return true;
}

bool kslicer::CudaRewriter::VisitMemberExpr_Impl(clang::MemberExpr* expr)             
{
  if(RewriteHashMapIteratorAccess(expr)) // 'it->first' ==> 'it->first()'
    return true;

  // 'm_img[int2(x, y)].w': 'operator[]' of an Image2D member (non-const, through the UBO) returns a reference to the texel which
  // has no fields, so its value is taken first: 'kslicer_cuda::texel(ubo->m_img[int2(x, y)]).w'
  if(auto pIndex = clang::dyn_cast<clang::CXXOperatorCallExpr>(expr->getBase()->IgnoreParenImpCasts());
     pIndex != nullptr && pIndex->getOperator() == clang::OO_Subscript && pIndex->getNumArgs() == 2 &&
     pIndex->getArg(0)->getType().getCanonicalType().getAsString().find("Image2D<") != std::string::npos)
  {
    m_rewriter.InsertTextBefore(pIndex->getBeginLoc(), "kslicer_cuda::texel(");
    m_rewriter.InsertTextAfterToken(pIndex->getEndLoc(), ")");
  }

  if(m_kernelMode)
  {
    std::string originalText = kslicer::GetRangeSourceCode(expr->getSourceRange(), m_compiler);
    std::string rewrittenText;
    if(NeedToRewriteMemberExpr(expr, rewrittenText))
    {
      ReplaceText(expr->getSourceRange(), rewrittenText);
      MarkRewritten(expr);
    }
  }

  return true; 
}

std::vector<std::string> kslicer::CudaSamplerMembers(const MainClassInfo& a_codeInfo)
{
  std::vector<std::string> res;
  for(const auto& member : a_codeInfo.allDataMembers)
    if(kslicer::IsSamplerTypeName(member.second.type))
      res.push_back(member.second.name);
  return res;
}

/// Image2D of kernels has a texture object for each Sampler member of the class (see templates_cuda/kslicer_cuda_rt.h),
/// the sampler of 'sample' selects one of them
///
bool kslicer::CudaRewriter::RewriteSamplerArgument(clang::CXXMemberCallExpr* f)
{
  const clang::CXXMethodDecl* pMethod = f->getMethodDecl();
  if(pMethod == nullptr || pMethod->getNameAsString() != "sample" || f->getNumArgs() != 2 || !WasNotRewrittenYet(f->getArg(0)))
    return false;
  const std::string argType = f->getArg(0)->getType().getNonReferenceType().getUnqualifiedType().getAsString();
  if(!kslicer::IsSamplerTypeName(argType))
    return false;

  const auto* pMember = clang::dyn_cast<clang::MemberExpr>(f->getArg(0)->IgnoreImpCasts());
  const auto samplers = kslicer::CudaSamplerMembers(*m_codeInfo);
  const auto pFound   = (pMember != nullptr) ? std::find(samplers.begin(), samplers.end(), pMember->getMemberDecl()->getNameAsString()) : samplers.end();
  if(pFound == samplers.end())
  {
    kslicer::PrintError("CUDA: the sampler of 'sample' must be a Sampler member of the class", f->getArg(0)->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }
  ReplaceText(f->getArg(0)->getSourceRange(), std::to_string(pFound - samplers.begin()));
  MarkRewritten(f->getArg(0));
  return true;
}

bool kslicer::CudaRewriter::VisitCXXMemberCallExpr_Impl(clang::CXXMemberCallExpr* f)  
{ 
  const clang::CXXMethodDecl* pMethod = f->getMethodDecl();
  auto pCallee = clang::dyn_cast<clang::MemberExpr>(f->getCallee()->IgnoreParens());

  RewriteSamplerArgument(f); // 'img.sample(m_sampler, uv)' ==> 'img.sample(0, uv)'

  // composition: 'm_pImpl->Func(x)' of the main class and 'Func(x)' inside the implementation ==> 'm_pImpl_Func(x)'
  //
  const auto pPrefix = m_codeInfo->composPrefix.find(kslicer::CleanTypeName(f->getObjectType().getAsString()));
  if(pMethod != nullptr && pPrefix != m_codeInfo->composPrefix.end() && WasNotRewrittenYet(f))
  {
    std::string text = pPrefix->second + "_" + pMethod->getNameAsString() + "(";
    for(unsigned i = 0; i < f->getNumArgs(); i++)
      text += ((i == 0) ? "" : ", ") + RecursiveRewrite(f->getArg(i));
    ReplaceText(f->getSourceRange(), text + ")");
    MarkRewritten(f);
    return true;
  }

  // hardware ray tracing (OptiX): 'm_pAccelStruct->RayQuery_NearestHit(p, d)' ==> 'kslicer_cuda::RayQuery_NearestHit<CRT_Hit>(kslicerAccel_m_pAccelStruct, p, d)';
  // 'kslicerAccel_<member>' is the handle of the scene in launch parameters of OptiX programs (templates_cuda/gen_optix.cu)
  //
  if(pMethod != nullptr && pCallee != nullptr && kslicer::IsAccelStruct(kslicer::CleanTypeName(f->getObjectType().getAsString())) && WasNotRewrittenYet(f))
  {
    const clang::Expr* base = pCallee->getBase()->IgnoreImpCasts();
    if(const auto* pOp = clang::dyn_cast<clang::CXXOperatorCallExpr>(base)) // 'std::shared_ptr<ISceneObject>::operator->'
      base = pOp->getArg(0)->IgnoreImpCasts();
    const auto* pMember = clang::dyn_cast<clang::MemberExpr>(base);
    const std::string method = pMethod->getNameAsString();
    const bool nearest = (method == "RayQuery_NearestHit" || method == "RayQuery_NearestHitMotion");
    const bool any     = (method == "RayQuery_AnyHit"     || method == "RayQuery_AnyHitMotion");
    if(pMember == nullptr || (!nearest && !any) || f->getNumArgs() < 2)
    {
      kslicer::PrintError("CUDA: only RayQuery_NearestHit and RayQuery_AnyHit of a member are supported for hardware ray tracing", f->getSourceRange(), m_compiler.getSourceManager());
      return true;
    }
    std::string text = "kslicer_cuda::" + std::string(nearest ? "RayQuery_NearestHit<" + kslicer::CleanTypeName(f->getType().getAsString()) + ">" : "RayQuery_AnyHit");
    text += "(kslicerAccel_" + pMember->getMemberDecl()->getNameAsString() + ", " + RecursiveRewrite(f->getArg(0)) + ", " + RecursiveRewrite(f->getArg(1)) + ")"; // no motion blur: 'time' is ignored
    ReplaceText(f->getSourceRange(), text);
    MarkRewritten(f);
    return true;
  }

  // virtual function of a hierarchy: 'p->Func(x)' ==> 'IShape_Func(p, x)', dispatch by tag (see GetHierarchiesCUDA)
  //
  if(pMethod != nullptr && pMethod->isVirtual() && pCallee != nullptr && !pCallee->hasQualifier() && WasNotRewrittenYet(f))
  {
    const std::string className = pMethod->getParent()->getNameAsString();
    if(m_codeInfo->m_vhierarchy.find(className) != m_codeInfo->m_vhierarchy.end())
    {
      std::string text = RecursiveRewrite(pCallee->getBase());
      if(!pCallee->isArrow())
        text = "&(" + text + ")";
      text = className + "_" + pMethod->getNameAsString() + "(" + text;
      for(unsigned i = 0; i < f->getNumArgs(); i++)
        text += ", " + RecursiveRewrite(f->getArg(i));
      ReplaceText(f->getSourceRange(), text + ")");
      MarkRewritten(f);
    }
  }

  return true; 
} 

bool kslicer::CudaRewriter::VisitFieldDecl_Impl(clang::FieldDecl* decl) { return true; }

std::string kslicer::CudaRewriter::VectorTypeContructorReplace(const std::string& fname, const std::string& callText)
{
  return fname + callText;
}

bool kslicer::CudaRewriter::VisitCXXConstructExpr_Impl(clang::CXXConstructExpr* call) 
{ 
  return true; 
} 

bool kslicer::CudaRewriter::VisitCallExpr_Impl(clang::CallExpr* call)
{
  // RTV (wavefront): a payload pointer is an array of all threads; passed to a function as is, it is moved to the current thread:
  // 'rndFloat4_Pseudo(a_gen)' ==> 'rndFloat4_Pseudo((a_gen + tid))'; '*a_gen' and 'a_gen->x' are rewritten to 'a_gen[tid]' elsewhere
  //
  if(m_kernelMode && !processFuncMember && m_pCurrKernel != nullptr && m_pCurrKernel->pattern == kslicer::PATTERN_TP::PATTERN_RTV &&
     !m_codeInfo->megakernelRTV && m_fakeOffsetExp != "")
  {
    for(unsigned i=0;i<call->getNumArgs();i++)
    {
      auto pRef = clang::dyn_cast<clang::DeclRefExpr>(call->getArg(i)->IgnoreParenImpCasts());
      if(pRef == nullptr || !clang::isa<clang::ParmVarDecl>(pRef->getDecl()) || !WasNotRewrittenYet(pRef))
        continue;
      const std::string argName = pRef->getDecl()->getNameAsString();
      if(!NameNeedsFakeOffset(argName))
        continue;
      ReplaceText(pRef->getSourceRange(), "(" + argName + " + " + m_fakeOffsetExp + ")");
      MarkRewritten(pRef);
    }
  }

  if(m_kernelMode && WasNotRewrittenYet(call) && !clang::isa<clang::CXXOperatorCallExpr>(call)) // 'a = LiteMath::min(a,b)' is processed in VisitCXXOperatorCallExpr
  {
    clang::FunctionDecl* fDecl = call->getDirectCallee();
    if(fDecl == nullptr)
      return true;

    const std::string fname    = fDecl->getNameInfo().getName().getAsString();
    const std::string callText = GetRangeSourceCode(call->getSourceRange(), m_compiler);
    const auto ddPos = callText.find("::");
    if(ddPos != std::string::npos && ddPos < callText.find('(')) // 'Base::f(...)' or 'LiteMath::f(...)', not '::' inside the arguments
    {
      std::string funcName = fname;
      const std::string baseClassName = callText.substr(0, ddPos);
      if(baseClassName != m_codeInfo->mainClassName && m_codeInfo->mainClassNames.find(baseClassName) != m_codeInfo->mainClassNames.end())
      {
        funcName = baseClassName + "_" + fname;
      }
      // explicit template arguments: 'LiteNN::MLPForward4LeakyReLU<IN, HIDDEN, OUT>(...)' ==> 'MLPForward4LeakyReLU<IN, HIDDEN, OUT>(...)'
      const auto* pRef = clang::dyn_cast<clang::DeclRefExpr>(call->getCallee()->IgnoreImpCasts());
      if(pRef != nullptr && pRef->hasExplicitTemplateArgs())
        funcName += GetRangeSourceCode(clang::SourceRange(pRef->getLAngleLoc(), pRef->getRAngleLoc()), m_compiler);
      const std::string lastRewrittenText = funcName + "(" + CompleteFunctionCallRewrite(call);
      ReplaceText(call->getSourceRange(), lastRewrittenText);
      MarkRewritten(call);
    }
  }

  return true; 
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// unually both for kernel and functions
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// unually both for kernel and functions

bool kslicer::CudaRewriter::VisitUnaryOperator_Impl(clang::UnaryOperator* expr)
{ 
  if(expr->isIncrementDecrementOp() && kslicer::GetHashMapSubscript(expr->getSubExpr()) != nullptr) // 'm_hist[key]++' ==> 'atomicAdd(&(ubo->m_hist[key]), ...)'
  {
    RewriteHashMapAtomicAdd(expr, expr->getSubExpr(), expr->isIncrementOp() ? "1" : "-1");
    return true;
  }

  if(m_kernelMode)
  {
    clang::Expr* subExpr = expr->getSubExpr();
    if(subExpr == nullptr)
      return true;

    const auto op = expr->getOpcodeStr(expr->getOpcode());
    if(op == "++" || op == "--") // detect ++ and -- for reduction
    {
      auto opRange = expr->getSourceRange();
      if(opRange.getEnd()   <= m_pCurrKernel->loopInsides.getBegin() || 
         opRange.getBegin() >= m_pCurrKernel->loopInsides.getEnd() ) // not inside loop
        return true;     
      
      const auto op = expr->getOpcodeStr(expr->getOpcode());
      std::string leftStr = kslicer::GetRangeSourceCode(subExpr->getSourceRange(), m_compiler);
  
      auto p = m_pCurrKernel->usedMembers.find(leftStr);
      if(p != m_pCurrKernel->usedMembers.end() && WasNotRewrittenYet(expr))
      {
        KernelInfo::ReductionAccess access;
        access.type      = KernelInfo::REDUCTION_TYPE::UNKNOWN;
        access.rightExpr = "";
        access.leftExpr  = leftStr;
        access.dataType  = subExpr->getType().getAsString();
  
        if(op == "++")
          access.type    = KernelInfo::REDUCTION_TYPE::ADD_ONE;
        else if(op == "--")
          access.type    = KernelInfo::REDUCTION_TYPE::SUB_ONE;
        
        std::string leftStr2   = RecursiveRewrite(expr->getSubExpr()); 
        std::string localIdStr = m_codeInfo->pShaderCC->LocalIdExpr(m_pCurrKernel->GetDim(), m_pCurrKernel->wgSize);
        ReplaceText(expr->getSourceRange(), leftStr2 + "Shared[" + localIdStr + "]++");
        MarkRewritten(expr);
      }
    }

    // detect " *something and &something"
    //
    const std::string exprInside = RecursiveRewrite(subExpr);

    // RTV wavefront: '*p' of payload ==> 'p[offset]'; in megakernels ('-megakernel 1') pointers to local variables of the
    // thread stay pointers
    if(op == "*" && !expr->canOverflow() && !m_codeInfo->megakernelRTV && CheckIfExprHasArgumentThatNeedFakeOffset(exprInside) && WasNotRewrittenYet(expr)) 
    {
      if(m_fakeOffsetExp == "")
        ReplaceText(expr->getSourceRange(), exprInside);
      else
        ReplaceText(expr->getSourceRange(), exprInside + "[" + m_fakeOffsetExp + "]");
      MarkRewritten(expr);
    }
  }
  
  return true; 
}

bool kslicer::CudaRewriter::VisitCXXOperatorCallExpr_Impl(clang::CXXOperatorCallExpr* expr) 
{ 
  if(m_kernelMode)
  {
    FunctionRewriter2::VisitCXXOperatorCallExpr_Impl(expr);
  }

  return true; 
}

bool kslicer::CudaRewriter::VisitVarDecl_Impl(clang::VarDecl* decl) 
{ 
  if(clang::isa<clang::ParmVarDecl>(decl)) // process else-where (VisitFunctionDecl_Impl)
    return true;

  if(m_kernelMode)
  {
    // ...
  }

  return true; 
}

bool kslicer::CudaRewriter::VisitCStyleCastExpr_Impl(clang::CStyleCastExpr* cast)           
{ 
  if(m_kernelMode)
  {
    // ...
  }

  return true;   
}

bool kslicer::CudaRewriter::VisitImplicitCastExpr_Impl(clang::ImplicitCastExpr* cast) 
{ 
  if(m_kernelMode)
  {
    // ...
  }

  return true; 
}

bool kslicer::CudaRewriter::VisitDeclStmt_Impl(clang::DeclStmt* decl)             
{ 
  RewriteLocalVarsInUBO(decl); // variables declared before the loop of IPV kernel are placed to UBO
  return true; 
}

bool kslicer::CudaRewriter::VisitReturnStmt_Impl(clang::ReturnStmt* ret)
{
  // RTV kernel which returns bool (wavefront): 'return expr;' ==> '{ kgenExitCond = expr; break; }', the kernel body is
  // inside 'do { ... } while(false)' and the epilog sets thread flags (see 'gen_class.cu'), as for Slang
  //
  const bool inKernelBody = m_kernelMode && m_pCurrKernel != nullptr && m_pCurrFuncInfo == nullptr && !processFuncMember;
  if(!inKernelBody || !m_pCurrKernel->isBoolTyped || m_pCurrKernel->pattern != kslicer::PATTERN_TP::PATTERN_RTV ||
     m_codeInfo->megakernelRTV || ret->getRetValue() == nullptr || !WasNotRewrittenYet(ret))
    return true;

  if(kslicer::IsInsideLoopOrSwitch(ret, m_compiler.getASTContext()))
    kslicer::PrintError("'return' inside a loop or switch of RTV kernel which returns bool is not supported, assign result to a variable and return it after the loop", ret->getSourceRange(), m_compiler.getSourceManager());
  const std::string retExprText = RecursiveRewrite(ret->getRetValue());
  ReplaceText(ret->getSourceRange(), "{ kgenExitCond = " + retExprText + "; break; }");
  MarkRewritten(ret);
  return true;
}

bool kslicer::CudaRewriter::VisitFloatingLiteral_Impl(clang::FloatingLiteral* expr) 
{
  return true;
}

bool kslicer::CudaRewriter::VisitArraySubscriptExpr_Impl(clang::ArraySubscriptExpr* arrayExpr) 
{ 
  if(m_kernelMode)
  {
    // ...
  }

  return true; 
}

bool kslicer::CudaRewriter::VisitUnaryExprOrTypeTraitExpr_Impl(clang::UnaryExprOrTypeTraitExpr* szOfExpr) 
{ 
  if(m_kernelMode)
  {
    // ...
  }

  return true; 
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// usually only for kernel
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////// usually only for kernel

bool kslicer::CudaRewriter::VisitCompoundAssignOperator_Impl(clang::CompoundAssignOperator* expr) 
{ 
  const std::string op = std::string(expr->getOpcodeStr());
  if((op == "+=" || op == "-=") && kslicer::GetHashMapSubscript(expr->getLHS()) != nullptr) // 'm_hist[key] += 1' ==> 'atomicAdd(&(ubo->m_hist[key]), ...)'
  {
    const std::string rhsText = RecursiveRewrite(expr->getRHS());
    RewriteHashMapAtomicAdd(expr, expr->getLHS(), (op == "+=") ? rhsText : "-(" + rhsText + ")");
    return true;
  }

  if(m_kernelMode)
  {
    return FunctionRewriter2::VisitCompoundAssignOperator_Impl(expr);
  }

  return true; 
}

bool kslicer::CudaRewriter::VisitBinaryOperator_Impl(clang::BinaryOperator* expr)
{
  if(m_kernelMode)
  {
    return FunctionRewriter2::VisitBinaryOperator_Impl(expr);
  }

  return true;
}

bool  kslicer::CudaRewriter::VisitDeclRefExpr_Impl(clang::DeclRefExpr* expr) 
{
  std::string text;
  if(LocalVarInUBOAccess(expr, text) && WasNotRewrittenYet(expr)) // 'x' ==> 'ubo->Kernel_x'
  {
    ReplaceText(expr->getSourceRange(), text);
    MarkRewritten(expr);
  }
  return true;
}

std::string kslicer::CudaRewriter::RecursiveRewrite(const clang::Stmt* expr)
{
  if(expr == nullptr)
    return "";
  if(clang::isa<clang::CXXDefaultArgExpr>(expr)) // default argument of function call: its value
    return RecursiveRewrite(clang::dyn_cast<clang::CXXDefaultArgExpr>(expr)->getExpr());
  
  std::string shallow;
  if(DetectAndRewriteShallowPattern(expr, shallow)) 
    return shallow;
    
  CudaRewriter rvCopy = *this;
  rvCopy.TraverseStmt(const_cast<clang::Stmt*>(expr));

  return kslicer::GetRewrittenText(m_rewriter, expr->getSourceRange());
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

kslicer::CudaCompiler::CudaCompiler(const std::string& a_prefix) : m_suffix(a_prefix)
{
  m_typesReplacement.clear(); 
}

// block expansion: 'LiteNN::LinearForwardBlock(w, matOffs, biasOffs, in, IN, out, OUT, BATCH)' is a loop of threads of the block
// over elements of 'out' (as in Slang without '-coop_matrix'); '-coop_matrix 1' is not used by CUDA
//
std::string kslicer::CudaCompiler::RewriteBEBlockFunction(const clang::CallExpr* a_call, std::shared_ptr<KernelRewriter> pRewriter, const KernelInfo& a_kernel)
{
  BELinearForwardArgs args;
  if(!ParseLinearForwardBlock(a_call, pRewriter, a_kernel, &args))
    return "// LiteNN::LinearForwardBlock: error";
  return BELinearForwardBlockLoop(args, a_kernel);
}

std::string kslicer::CudaCompiler::LocalIdExpr(uint32_t a_kernelDim, uint32_t a_wgSize[3]) const
{
  if(a_kernelDim == 1)
    return "threadIdx.x";
  else if(a_kernelDim == 2)
  {
    std::stringstream strOut;
    strOut << "threadIdx.x + " << a_wgSize[0] << "*threadIdx.y";
    return strOut.str();
  }
  else if(a_kernelDim == 3)
  {
    std::stringstream strOut;
    strOut << "threadIdx.x + " << a_wgSize[0] << "*threadIdx.y + " << a_wgSize[0]*a_wgSize[1] << "*threadIdx.z";
    return strOut.str();
  }
  else
  {
    std::cout << "  [CudaCompiler::LocalIdExpr]: Error, bad kernelDim = " << a_kernelDim << std::endl;
    return "threadIdx.x";
  }
}

void kslicer::CudaCompiler::GetThreadSizeNames(std::string a_strs[3]) const
{
  a_strs[0] = "iNumElementsX";
  a_strs[1] = "iNumElementsY";
  a_strs[2] = "iNumElementsZ";
}

std::string kslicer::CudaCompiler::GetSubgroupOpCode(const kslicer::KernelInfo::ReductionAccess& a_access) const
{
  std::string res = "WaveActiveSumUnknown"; 
  switch(a_access.type)
  {
    case KernelInfo::REDUCTION_TYPE::ADD_ONE:
    case KernelInfo::REDUCTION_TYPE::ADD:
    res = "WarpReduceSum";
    break;

    case KernelInfo::REDUCTION_TYPE::SUB:
    case KernelInfo::REDUCTION_TYPE::SUB_ONE:
    res = "WarpReduceSum";
    break;

    case KernelInfo::REDUCTION_TYPE::FUNC:
    {
      if(a_access.funcName == "min" || a_access.funcName == "std::min") res = "WarpReduceMin";
      if(a_access.funcName == "max" || a_access.funcName == "std::max") res = "WarpReduceMax";
    }
    break;

    case KernelInfo::REDUCTION_TYPE::MUL:
    res = "WarpReduceMul";
    break;

    default:
    break;
  };
  return res;
}

std::string kslicer::CudaCompiler::GetAtomicImplCode(const kslicer::KernelInfo::ReductionAccess& a_access) const
{
  std::string res = "atomicUnknown";
  switch(a_access.type)
  {
    case KernelInfo::REDUCTION_TYPE::ADD_ONE:
    case KernelInfo::REDUCTION_TYPE::ADD:
    res = "atomicAdd";
    break;

    case KernelInfo::REDUCTION_TYPE::SUB:
    case KernelInfo::REDUCTION_TYPE::SUB_ONE:
    res = "atomicAdd";
    break;

    case KernelInfo::REDUCTION_TYPE::FUNC:
    {
      if(a_access.funcName == "min" || a_access.funcName == "std::min") res = "atomicMin";
      if(a_access.funcName == "max" || a_access.funcName == "std::max") res = "atomicMax";
    }
    break;

    default:
    break;
  };
  return res;
}

std::string kslicer::CudaCompiler::ProcessBufferType(const std::string& a_typeName) const
{
  std::string type = kslicer::CleanTypeName(a_typeName);
  ReplaceFirst(type, "*", "");
  
  if(type[type.size()-1] == ' ')
    type = type.substr(0, type.size()-1);

  return type;
}

std::string kslicer::CudaCompiler::RewritePushBack(const std::string& memberNameA, const std::string& memberNameB, const std::string& newElemValue) const
{
  return std::string("{ uint offset = 0; InterlockedAdd(") + UBOAccess(memberNameB) + ", 1, offset); " + memberNameA + "[offset] = " + newElemValue + ";}";
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

std::shared_ptr<kslicer::FunctionRewriter> kslicer::CudaCompiler::MakeFuncRewriter(clang::Rewriter &R, const clang::CompilerInstance& a_compiler, 
                                                                                    MainClassInfo* a_codeInfo, kslicer::ShittyFunction a_shit)
{
  auto pFunc = std::make_shared<CudaRewriter>(R, a_compiler, a_codeInfo);
  pFunc->m_shit = a_shit;
  return pFunc;
}

std::shared_ptr<kslicer::KernelRewriter> kslicer::CudaCompiler::MakeKernRewriter(clang::Rewriter &R, const clang::CompilerInstance& a_compiler, 
                                                                                 MainClassInfo* a_codeInfo, kslicer::KernelInfo& a_kernel, const std::string& fakeOffs)
{
  auto pFunc = std::make_shared<CudaRewriter>(R, a_compiler, a_codeInfo);
  pFunc->InitKernelData(a_kernel, fakeOffs);
  return std::make_shared<KernelRewriter2>(R, a_compiler, a_codeInfo, a_kernel, fakeOffs, pFunc);
}


//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void kslicer::CudaCompiler::GenerateShaders(nlohmann::json& a_kernelsJson, const MainClassInfo* a_codeInfo, const kslicer::TextGenSettings& a_settings)
{
  
}


// methods of structs are compiled for the device: 'KSLICER_DEV' (__device__ for nvcc) before every method written in the struct
//
static void CollectMethodsCUDA(const clang::CXXRecordDecl* a_record, std::vector<clang::SourceLocation>& a_locs)
{
  for(const clang::Decl* pDecl : a_record->decls())
  {
    if(pDecl->isImplicit())
      continue;
    const clang::FunctionDecl* pFunc = clang::dyn_cast<clang::FunctionDecl>(pDecl);
    if(const auto* pTempl = clang::dyn_cast<clang::FunctionTemplateDecl>(pDecl))
      pFunc = pTempl->getTemplatedDecl();
    if(pFunc != nullptr && clang::isa<clang::CXXMethodDecl>(pFunc) && !pFunc->isDeleted() && !pFunc->isDefaulted())
      a_locs.push_back(pFunc->getInnerLocStart());
    else if(const auto* pNested = clang::dyn_cast<clang::CXXRecordDecl>(pDecl))
      CollectMethodsCUDA(pNested, a_locs);
  }
}

// methods of a struct which are only declared in it and defined out of it ('float SphereLight::Attenuation(float) const { ... }')
//
static void CollectOutOfLineMethodsCUDA(const clang::CXXRecordDecl* a_record, std::vector<const clang::FunctionDecl*>& a_defs)
{
  for(const clang::Decl* pDecl : a_record->decls())
  {
    if(pDecl->isImplicit())
      continue;
    const clang::FunctionDecl* pFunc = clang::dyn_cast<clang::FunctionDecl>(pDecl);
    const clang::FunctionDecl* pDef  = nullptr;
    if(pFunc != nullptr && clang::isa<clang::CXXMethodDecl>(pFunc) && pFunc->hasBody(pDef) && pDef != nullptr && pDef->isOutOfLine())
      a_defs.push_back(pDef);
    else if(const auto* pNested = clang::dyn_cast<clang::CXXRecordDecl>(pDecl))
      CollectOutOfLineMethodsCUDA(pNested, a_defs);
  }
}

std::string kslicer::CudaCompiler::PrintHeaderDecl(const DeclInClass& a_decl, const clang::CompilerInstance& a_compiler, std::shared_ptr<kslicer::FunctionRewriter> a_pRewriter)
{
  std::string typeInCL = a_decl.type;
  ReplaceFirst(typeInCL, "struct ", "");
  ReplaceFirst(typeInCL, "LiteMath::", "");

  std::string originalText = kslicer::GetRangeSourceCode(a_decl.srcRange, a_compiler);

  std::string result = "";
  switch(a_decl.kind)
  {
    case kslicer::DECL_IN_CLASS::DECL_STRUCT:
    {
      const auto& sm     = a_compiler.getSourceManager();
      const auto* record = clang::dyn_cast_or_null<clang::CXXRecordDecl>(a_decl.astNode);
      std::vector<clang::SourceLocation> methods;
      if(record != nullptr)
        CollectMethodsCUDA(record, methods);
      const clang::SourceLocation begin = sm.getFileLoc(a_decl.srcRange.getBegin());
      std::vector<size_t> offsets;
      for(auto loc : methods)
      {
        loc = sm.getFileLoc(loc);
        if(sm.getFileID(loc) != sm.getFileID(begin))
          continue;
        const unsigned offs = sm.getFileOffset(loc), offsBegin = sm.getFileOffset(begin);
        if(offs >= offsBegin && offs - offsBegin < originalText.size())
          offsets.push_back(offs - offsBegin);
      }
      std::sort(offsets.begin(), offsets.end());
      for(auto p = offsets.rbegin(); p != offsets.rend(); ++p)
        originalText.insert(*p, "KSLICER_DEV ");
      result = originalText + ";";
      std::vector<const clang::FunctionDecl*> outOfLine;
      if(record != nullptr)
        CollectOutOfLineMethodsCUDA(record, outOfLine);
      for(const auto* pDef : outOfLine) // 'inline': the header is included in several translation units
        result += "\n\n  KSLICER_DEV inline " + kslicer::GetRangeSourceCode(pDef->getSourceRange(), a_compiler);
    }
    break;
    case kslicer::DECL_IN_CLASS::DECL_CONSTANT:
    for(const auto& pair : kslicer::SortByKeysByLen(m_typesReplacement)) // longest first: "unsigned int" before "unsigned"
      ReplaceFirst(typeInCL, pair.first, pair.second);
    if(originalText == "")
      originalText = a_decl.lostValue;
    if(a_decl.varNode != nullptr && a_decl.varNode->getType()->isArithmeticType()) // usable in device code
    {
      ReplaceFirst(typeInCL, "const ", "");
      result = "static constexpr KSLICER_DEV_VAR " + typeInCL + " " + a_decl.name + " = " + originalText + ";";
    }
    else if(a_decl.isArray) // device memory: a host array can not be read in kernels
    {
      ReplaceFirst(typeInCL, "const ", "");
      result = "static KSLICER_DEV const " + typeInCL + " " + a_decl.name + "[" + std::to_string(a_decl.arraySize) + "] = " + originalText + ";";
    }
    else
      result = "static " + typeInCL + " " + a_decl.name + " = " + originalText + ";";
    break;
    case kslicer::DECL_IN_CLASS::DECL_TYPEDEF:
    for(const auto& pair : kslicer::SortByKeysByLen(m_typesReplacement)) // longest first: "unsigned int" before "unsigned"
      ReplaceFirst(typeInCL, pair.first, pair.second);
    {
      // typedefs are written before structs: 'struct X;' declares 'X' of the device namespace. 'typedef struct X Y;' alone would
      // refer to the host '::X' if the host compiler sees it too (host part of the generated class includes the user headers)
      const auto* pTypedef = clang::dyn_cast_or_null<clang::TypedefNameDecl>(a_decl.astNode);
      const auto* pRecord  = (pTypedef != nullptr) ? pTypedef->getUnderlyingType().getCanonicalType()->getAsRecordDecl() : nullptr;
      const bool userRecord = (pRecord != nullptr) && !pRecord->getName().empty() && !pRecord->getDeclContext()->getRedeclContext()->isNamespace(); // not LiteMath, std
      if(kslicer::IsLiteMathSelfAliasCUDA(a_decl))
        result = "// " + a_decl.name + " is LiteMath::" + a_decl.name + " (using-declaration at the beginning of the namespace)";
      else if(userRecord)
      {
        const std::string recordDecl = std::string(pRecord->isUnion() ? "union " : "struct ") + pRecord->getNameAsString();
        result = recordDecl + "; typedef " + recordDecl + " " + a_decl.name + ";";
      }
      else
        result = "typedef " + typeInCL + " " + a_decl.name + ";";
    }
    break;
    default:
    break;
  };
  return result;
}

std::string kslicer::CudaCompiler::RTVGetFakeOffsetExpression(const kslicer::KernelInfo& a_funcInfo, const std::vector<kslicer::ArgFinal>& threadIds)
{
  // RTV: index of the thread in arrays of payload ('*p' ==> 'p[offset]') and of thread flags; the numbers of threads are
  // arguments of RTV kernels (see 'gen_class.cu')
  std::string names[3];
  this->GetThreadSizeNames(names);
  if(threadIds.size() == 1)
    return threadIds[0].name;
  else if(threadIds.size() == 2)
    return "(" + threadIds[0].name + " + " + threadIds[1].name + "*" + names[0] + ")";
  else if(threadIds.size() == 3)
    return "(" + threadIds[0].name + " + (" + threadIds[1].name + " + " + threadIds[2].name + "*" + names[1] + ")*" + names[0] + ")";
  else
    return "tid";
} 
