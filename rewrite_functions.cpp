#include "kslicer.h"
//#include "class_gen.h"
#include "extractor.h"
#include "ast_matchers.h"

#include <sstream>
#include <unordered_map>
#include <cctype>
#include <algorithm>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::FunctionRewriter::VisitFunctionDecl_Impl(clang::FunctionDecl* fDecl)
{
  auto hash = kslicer::GetHashOfSourceRange(fDecl->getBody()->getSourceRange());
  if(m_codeInfo->m_functionsDone.find(hash) == m_codeInfo->m_functionsDone.end())
  {
    kslicer::RewrittenFunction done;
    done.funDecl = kslicer::GetRangeSourceCode(fDecl->getSourceRange(),            m_compiler); 
    auto posBrace = done.funDecl.find("{");
    if(posBrace != std::string::npos)
      done.funDecl = done.funDecl.substr(0,posBrace); // discard func body source code
    done.funBody = kslicer::GetRangeSourceCode(fDecl->getBody()->getSourceRange(), m_compiler);
    m_codeInfo->m_functionsDone[hash] = done;
  } 
  return true;
}

std::string kslicer::FunctionRewriter::FunctionCallRewrite(const CallExpr* call)
{
  const FunctionDecl* fDecl = call->getDirectCallee();  
  if(fDecl == nullptr)             // definitely can't process nullpointer 
    return "[FunctionRewriter::FunctionCallRewrite_ERROR]";
  
  std::string argsType = "";
  if(call->getNumArgs() > 0)
  {
    const Expr* firstArgExpr = call->getArgs()[0];
    const QualType qt        = firstArgExpr->getType();
    argsType                 = qt.getAsString();
  }
  
  std::string fname   = fDecl->getNameInfo().getName().getAsString();
  std::string textRes = m_codeInfo->pShaderCC->ReplaceCallFromStdNamespace(fname, argsType);
  //std::string textRes = fDecl->getNameInfo().getName().getAsString();

  textRes += "(";
  for(unsigned i=0;i<call->getNumArgs();i++)
  {
    textRes += RecursiveRewrite(call->getArg(i));
    if(i < call->getNumArgs()-1)
      textRes += ",";
  }
  textRes += ")";

  return textRes;
}

std::string kslicer::FunctionRewriter::FunctionCallRewriteNoName(const CXXConstructExpr* call)
{
  std::string textRes = "(";
  for(unsigned i=0;i<call->getNumArgs();i++)
  {
    textRes += RecursiveRewrite(kslicer::RemoveImplicitCast(call->getArg(i)));
    if(i < call->getNumArgs()-1)
      textRes += ",";
  }
  return textRes + ")";
}

std::string kslicer::FunctionRewriter::FunctionCallRewrite(const CXXConstructExpr* call)
{
  std::string textRes = call->getConstructor()->getNameInfo().getName().getAsString();
  return textRes + FunctionCallRewriteNoName(call);
}

bool kslicer::FunctionRewriter::VisitCallExpr_Impl(CallExpr* call)
{
  if(isa<CXXMemberCallExpr>(call)) // process in VisitCXXMemberCallExpr
    return true;

  const FunctionDecl* fDecl = call->getDirectCallee();  
  if(fDecl == nullptr)             // definitely can't process nullpointer 
    return true;

  // Get name of function
  //
  std::string fname = fDecl->getNameInfo().getName().getAsString();
  //std::cout << "[VisitCallExpr]: fname = " << fname.c_str() << std::endl;

  if(fDecl->isInStdNamespace())
  {
    std::string argsType = "";
    if(call->getNumArgs() > 0)
    {
      const Expr* firstArgExpr = call->getArgs()[0];
      const QualType qt        = firstArgExpr->getType();
      argsType                 = qt.getAsString();
    }
    
    if(WasNotRewrittenYet(call))
    { 
      auto debugMeIn = GetRangeSourceCode(call->getSourceRange(), m_compiler);     
      auto textRes   = FunctionCallRewrite(call);
      ReplaceText(call->getSourceRange(), textRes);
      MarkRewritten(call);
      //std::cout << "  " << text.c_str() << " of type " << argsType.c_str() << "; --> " <<  textRes.c_str() << std::endl;
    }
  }
 
  return true;
}

std::string kslicer::FunctionRewriter::VectorTypeContructorReplace(const std::string& fname, const std::string& callText)
{
  return std::string("make_") + fname + callText;
}

std::string kslicer::FunctionRewriter::RewriteConstructCall(clang::CXXConstructExpr* call)
{
  clang::CXXConstructorDecl* ctorDecl = call->getConstructor();
  assert(ctorDecl != nullptr);
  const std::string fname = ctorDecl->getNameInfo().getName().getAsString();

  const std::string text = FunctionCallRewriteNoName(call);
  std::string textRes    = VectorTypeContructorReplace(fname, text); 
  if(fname == "complex" && call->getNumArgs() == 1)
    textRes = "to_complex" + text;
  else if(fname == "complex" && call->getNumArgs() == 2)
    textRes = "make_complex" + text;
  return textRes;
}

bool kslicer::FunctionRewriter::VisitCXXConstructExpr_Impl(clang::CXXConstructExpr* call)
{
  const std::string debugText = GetRangeSourceCode(call->getSourceRange(), m_compiler);
     
  clang::CXXConstructorDecl* ctorDecl = call->getConstructor();
  assert(ctorDecl != nullptr);
  const std::string fname = ctorDecl->getNameInfo().getName().getAsString();

  if(kslicer::IsVectorContructorNeedsReplacement(fname) && WasNotRewrittenYet(call) && !ctorDecl->isCopyOrMoveConstructor() && call->getNumArgs() > 0 ) //
  {
    const std::string textRes = RewriteConstructCall(call);
    ReplaceText(call->getSourceRange(), textRes);
    MarkRewritten(call);
  }

  return true;
}


bool kslicer::FunctionRewriter::VisitInitListExpr_Impl(clang::InitListExpr* expr)
{
  const clang::InitListExpr* pSyntactic = (expr->isSyntacticForm() || expr->getSyntacticForm() == nullptr) ? expr : expr->getSyntacticForm();
  if(!m_codeInfo->pShaderCC->UsesStructPadding() || !WasNotRewrittenYet(pSyntactic))
    return true;
  const std::string text = kslicer::RewriteInitListWithPadding(expr, m_compiler.getASTContext(), [this](const clang::Stmt* a_node) { return RecursiveRewrite(a_node); });
  if(text != "")
  {
    ReplaceText(pSyntactic->getSourceRange(), text);
    MarkRewritten(pSyntactic);
  }
  return true;
}

bool kslicer::FunctionRewriter::VisitCXXOperatorCallExpr_Impl(clang::CXXOperatorCallExpr* expr)
{
  std::string op        = kslicer::GetRangeSourceCode(clang::SourceRange(expr->getOperatorLoc()), m_compiler); 
  std::string debugText = kslicer::GetRangeSourceCode(expr->getSourceRange(), m_compiler);   

  static kslicer::umap<std::string, std::string> remapOp = {{"+","add"}, {"-","sub"}, {"*","mul"}, {"/","div"}};

  if((op == "+" || op == "-" || op == "*" || op == "/") && WasNotRewrittenYet(expr))
  {
    clang::Expr* left  = kslicer::RemoveImplicitCast(expr->getArg(0));
    clang::Expr* right = kslicer::RemoveImplicitCast(expr->getArg(1));

    const std::string leftType  = left->getType().getAsString();
    const std::string rightType = right->getType().getAsString();
    const std::string keyType   = "complex"; 

    if(leftType == keyType || rightType == keyType)
    {
      const std::string leftText  = RecursiveRewrite(left);
      const std::string rightText = RecursiveRewrite(right);
      
      std::string rewrittenOp;
      {
        if(leftType == keyType && rightType == keyType)
          rewrittenOp = keyType + "_" + remapOp[op] + "(" + leftText + "," + rightText + ")";
        else if (leftType == keyType)
          rewrittenOp = keyType + "_" + remapOp[op] + "_real(" + leftText + "," + rightText + ")";
        else if(rightType == keyType)
          rewrittenOp =  "real_" + remapOp[op] + "_" + keyType + "(" + leftText + "," + rightText + ")";
      }
      ReplaceText(expr->getSourceRange(), rewrittenOp);
      MarkRewritten(expr);
    }
  }
  return true;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Optional output pointers of helper functions:
//
//   Vec3f Evaluate(..., float* oPdfW = NULL) { ...; if(oPdfW) *oPdfW = pdf; ... }
//
// Pointer parameters become 'inout' parameters in shaders, so a null pointer can not be passed and 'if(oPdfW)' would test
// the value. For a parameter that is checked against null in the function body we add 'bool oPdfW_isValid' parameter,
// rewrite the checks to it, pass 'true' for usual arguments and a dummy variable with 'false' instead of null pointers:
//
//   float3 Evaluate(..., inout float oPdfW, bool oPdfW_isValid) { ...; if(oPdfW_isValid) oPdfW = pdf; ... }
//   Evaluate(..., kgen_nullptr_float, false);
//
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const clang::ParmVarDecl* RefersToParam(const clang::Expr* a_expr)
{
  if(a_expr == nullptr)
    return nullptr;
  auto pRef = clang::dyn_cast<clang::DeclRefExpr>(a_expr->IgnoreParenImpCasts());
  if(pRef == nullptr)
    return nullptr;
  return clang::dyn_cast<clang::ParmVarDecl>(pRef->getDecl());
}

static bool IsNullPtrConstant(const clang::Expr* a_expr, clang::ASTContext& a_ctx)
{
  if(a_expr == nullptr)
    return false;
  if(auto pDefault = clang::dyn_cast<clang::CXXDefaultArgExpr>(a_expr))
    a_expr = pDefault->getExpr();
  const clang::Expr* expr = a_expr->IgnoreParenImpCasts();
  if(!a_expr->getType()->isPointerType() && !a_expr->getType()->isNullPtrType())
    return false;
  return expr->isNullPointerConstant(a_ctx, clang::Expr::NPC_ValueDependentIsNotNull) != clang::Expr::NPCK_NotNull;
}

/// if 'a_expr' is a null check of a parameter ('p', 'p == NULL', 'p != nullptr'), returns the parameter and the sense of the check
static const clang::ParmVarDecl* NullCheckOfParam(const clang::Expr* a_expr, clang::ASTContext& a_ctx, bool& a_notNull)
{
  if(auto pCast = clang::dyn_cast<clang::ImplicitCastExpr>(a_expr))
  {
    a_notNull = true;
    return (pCast->getCastKind() == clang::CK_PointerToBoolean) ? RefersToParam(pCast->getSubExpr()) : nullptr;
  }
  auto pBin = clang::dyn_cast<clang::BinaryOperator>(a_expr);
  if(pBin == nullptr || !pBin->isEqualityOp())
    return nullptr;
  a_notNull = (pBin->getOpcode() == clang::BO_NE);
  const clang::ParmVarDecl* pLeft  = RefersToParam(pBin->getLHS());
  const clang::ParmVarDecl* pRight = RefersToParam(pBin->getRHS());
  if(pLeft != nullptr && pLeft->getType()->isPointerType() && IsNullPtrConstant(pBin->getRHS(), a_ctx))
    return pLeft;
  if(pRight != nullptr && pRight->getType()->isPointerType() && IsNullPtrConstant(pBin->getLHS(), a_ctx))
    return pRight;
  return nullptr;
}

namespace
{
  struct NullCheckFinder : public clang::RecursiveASTVisitor<NullCheckFinder>
  {
    NullCheckFinder(const clang::ParmVarDecl* a_param, clang::ASTContext& a_ctx) : param(a_param), ctx(a_ctx) {}
    bool Check(const clang::Expr* a_expr)
    {
      bool notNull = true;
      if(NullCheckOfParam(a_expr, ctx, notNull) == param)
        found = true;
      return !found;
    }
    bool VisitImplicitCastExpr(clang::ImplicitCastExpr* a_cast) { return Check(a_cast); }
    bool VisitBinaryOperator(clang::BinaryOperator* a_op)       { return Check(a_op);   }
    bool VisitCallExpr(clang::CallExpr* a_call) // 'g(oPdf)' where 'g' checks its parameter: 'oPdf' is checked as well (it gets a validity flag to forward)
    {
      const clang::FunctionDecl* pCallee = a_call->getDirectCallee();
      if(pCallee == nullptr || clang::isa<clang::CXXOperatorCallExpr>(a_call))
        return true;
      for(unsigned i=0; i<a_call->getNumArgs() && i<pCallee->getNumParams(); i++)
      {
        if(RefersToParam(a_call->getArg(i)) == param && kslicer::IsNullCheckedParam(pCallee, i))
        {
          found = true;
          break;
        }
      }
      return !found;
    }

    const clang::ParmVarDecl* param;
    clang::ASTContext&        ctx;
    bool                      found = false;
  };
}

bool kslicer::IsNullCheckedParam(const clang::FunctionDecl* a_func, unsigned a_paramId)
{
  if(a_func == nullptr)
    return false;
  const clang::FunctionDecl* pDef = a_func->getDefinition(); // the callee of a call may be a declaration with other ParmVarDecl nodes
  if(pDef == nullptr || pDef->getBody() == nullptr || a_paramId >= pDef->getNumParams())
    return false;
  const clang::ParmVarDecl* pParam = pDef->getParamDecl(a_paramId);
  if(!pParam->getType()->isPointerType())
    return false;

  static std::unordered_map<const clang::ParmVarDecl*, bool> cache; // only lookups, the order of elements is not used
  auto p = cache.find(pParam);
  if(p != cache.end())
    return p->second;

  cache[pParam] = false;                                         // recursive calls do not check the parameter by themselves
  NullCheckFinder finder(pParam, pDef->getASTContext());
  finder.TraverseStmt(pDef->getBody());
  cache[pParam] = finder.found;
  return finder.found;
}

static bool IsNullCheckedParamDecl(const clang::ParmVarDecl* a_param)
{
  auto pFunc = (a_param == nullptr) ? nullptr : clang::dyn_cast<clang::FunctionDecl>(a_param->getDeclContext());
  return pFunc != nullptr && kslicer::IsNullCheckedParam(pFunc, a_param->getFunctionScopeIndex());
}

std::string kslicer::FunctionRewriter::NullPointerArgText(const clang::FunctionDecl* a_callee, unsigned a_paramId, const clang::Expr* a_arg, bool& a_isNull)
{
  a_isNull = false;
  if(a_paramId >= a_callee->getNumParams() || !a_callee->getParamDecl(a_paramId)->getType()->isPointerType())
    return "";
  const std::string fileName = std::string(m_compiler.getSourceManager().getFilename(a_callee->getSourceRange().getBegin()));
  if(m_codeInfo == nullptr || m_codeInfo->IsInExcludedFolder(fileName)) // functions from ignored folders (LiteMath) are not translated
    return "";
  const bool nullChecked = kslicer::IsNullCheckedParam(a_callee, a_paramId);
  a_isNull = IsNullPtrConstant(a_arg, m_compiler.getASTContext());
  if(a_isNull)
  {
    clang::QualType pointee = a_callee->getParamDecl(a_paramId)->getType()->getPointeeType().getUnqualifiedType();
    const std::string typeName = RewriteStdVectorTypeStr(pointee.getAsString());
    std::string dummyName = "kgen_nullptr_";
    for(char c : typeName)
      dummyName += std::isalnum((unsigned char)c) ? c : '_';
    m_codeInfo->nullPtrDummies[dummyName] = typeName;
    return nullChecked ? dummyName + ", false" : dummyName;
  }
  if(!nullChecked)
    return "";
  const clang::ParmVarDecl* pForwarded = RefersToParam(a_arg);           // 'g(oPdf)' inside 'f(float* oPdf)': forward validity of the caller's parameter
  if(pForwarded != nullptr && pForwarded->getType()->isPointerType() && IsNullCheckedParamDecl(pForwarded))
    return pForwarded->getNameAsString() + "_isValid";
  return "true";
}

void kslicer::FunctionRewriter::RewriteNullablePointerArgs(clang::CallExpr* call)
{
  if(!NullablePointersSupported() || call == nullptr || clang::isa<clang::CXXOperatorCallExpr>(call) || call->getRParenLoc().isInvalid())
    return;
  const clang::FunctionDecl* pCallee = call->getDirectCallee();
  if(pCallee == nullptr)
    return;
  for(unsigned i=0; i<call->getNumArgs() && i<pCallee->getNumParams(); i++)
  {
    const clang::Expr* pArg = call->getArg(i);
    if(clang::isa<clang::CXXDefaultArgExpr>(pArg)) // processed in AppendDefaultArgs
      break;
    bool isNull = false;
    const std::string text = NullPointerArgText(pCallee, i, pArg, isNull);
    if(text == "")
      continue;
    const uint64_t key = kslicer::GetHashOfSourceRange(pArg->getSourceRange()) ^ uint64_t(0x51ED27A3C4B1F00Dull);
    if(m_pRewrittenNodes->find(key) != m_pRewrittenNodes->end())
      continue;
    m_pRewrittenNodes->insert(key);
    if(isNull)
    {
      ReplaceText(pArg->getSourceRange(), text);
      MarkRewritten(pArg);
    }
    else
      m_rewriter.InsertTextAfterToken(pArg->getEndLoc(), ", " + text);
  }
}

bool kslicer::FunctionRewriter::RewriteNullPointerCheck(const clang::Expr* a_expr)
{
  if(!NullablePointersSupported() || a_expr == nullptr || !WasNotRewrittenYet(a_expr))
    return false;
  bool notNull = true;
  const clang::ParmVarDecl* pParam = NullCheckOfParam(a_expr, m_compiler.getASTContext(), notNull);
  if(pParam == nullptr || !IsNullCheckedParamDecl(pParam))
    return false;
  const std::string flag = pParam->getNameAsString() + "_isValid";
  ReplaceText(a_expr->getSourceRange(), notNull ? flag : "(!" + flag + ")");
  MarkRewritten(a_expr);
  return true;
}

void kslicer::FunctionRewriter::AppendDefaultArgs(clang::CallExpr* call)
{
  if(call == nullptr || clang::isa<clang::CXXOperatorCallExpr>(call) || !WasNotRewrittenYet(call) || call->getRParenLoc().isInvalid())
    return;
  unsigned firstDefault = call->getNumArgs();
  for(unsigned i=0; i<call->getNumArgs(); i++)
  {
    if(clang::isa<clang::CXXDefaultArgExpr>(call->getArg(i)))
    {
      firstDefault = i;
      break;
    }
  }
  if(firstDefault == call->getNumArgs())
    return;
  
  // the same call may be visited several times (by copies of rewriter in RecursiveRewrite), insert default arguments only once
  const uint64_t key = kslicer::GetHashOfSourceRange(clang::SourceRange(call->getRParenLoc(), call->getRParenLoc())) ^ uint64_t(0x9E3779B97F4A7C15ull);
  if(m_pRewrittenNodes->find(key) != m_pRewrittenNodes->end())
    return;
  m_pRewrittenNodes->insert(key);

  const clang::FunctionDecl* pCallee = call->getDirectCallee();
  std::string text;
  for(unsigned i=firstDefault; i<call->getNumArgs(); i++)
  {
    if(i != 0)
      text += ", ";
    bool isNull = false;
    const std::string nullText = (NullablePointersSupported() && pCallee != nullptr) ? NullPointerArgText(pCallee, i, call->getArg(i), isNull) : std::string("");
    if(isNull)
      text += nullText;
    else if(nullText != "")
      text += RecursiveRewrite(call->getArg(i)) + ", " + nullText;
    else
      text += RecursiveRewrite(call->getArg(i));
  }
  if(NullablePointersSupported()) // after ', true' which may be inserted for the last explicit argument at the same location (RewriteNullablePointerArgs)
    m_rewriter.InsertTextAfter(call->getRParenLoc(), text);
  else
    m_rewriter.InsertTextBefore(call->getRParenLoc(), text);
}

std::string kslicer::FunctionRewriter::RecursiveRewrite(const clang::Stmt* expr)
{
  if(expr == nullptr)
    return "";
  if(clang::isa<clang::CXXDefaultArgExpr>(expr)) // default argument of function call: its value
    return RecursiveRewrite(clang::dyn_cast<clang::CXXDefaultArgExpr>(expr)->getExpr());
  FunctionRewriter rvCopy = *this;
  rvCopy.TraverseStmt(const_cast<clang::Stmt*>(expr));

  return kslicer::GetRewrittenText(m_rewriter, expr->getSourceRange());
}

kslicer::RewrittenFunction kslicer::FunctionRewriter::RewriteFunction(clang::FunctionDecl* fDecl)
{
  kslicer::RewrittenFunction done;
  done.funDecl = RewriteFuncDecl(fDecl); 
  done.funBody = RecursiveRewrite(fDecl->getBody());
  return done;
}

std::string kslicer::FunctionRewriter::RewriteFuncDecl(clang::FunctionDecl* fDecl)
{
  std::string declText = kslicer::GetRangeSourceCode(fDecl->getSourceRange(), m_compiler); 
  auto posBrace = declText.find("{");
  if(posBrace != std::string::npos)
    declText = declText.substr(0,posBrace); // discard func body source code
  return declText;
}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void kslicer::MarkRewrittenRecursive(const clang::Stmt* currNode, kslicer::uset<uint64_t>& a_rewrittenNodes)
{
  kslicer::NodesMarker rv(a_rewrittenNodes); 
  rv.TraverseStmt(const_cast<clang::Stmt*>(currNode));
}

void kslicer::MarkRewrittenRecursive(const clang::Decl* currNode, kslicer::uset<uint64_t>& a_rewrittenNodes)
{
  kslicer::NodesMarker rv(a_rewrittenNodes); 
  rv.TraverseDecl(const_cast<clang::Decl*>(currNode));
}
