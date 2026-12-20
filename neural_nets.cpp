#include "kslicer.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ParentMapContext.h"
#include "llvm/Support/Path.h"

#include <set>

// LiteNN (apps/LiteMathAux/neural.h): small neural networks evaluated per thread with cooperative vectors.
//
// 'LinearForward(m_weights.data(), m_layers[i], in, inDim, out, outDim)' binds weights vector 'm_weights' to table of layers 'm_layers'.
// Generated 'CommitDeviceData()' repacks matrices of such weights to 'InferencingOptimal' layout and uploads 'm_layers' with GPU offsets.
// 'MLPForward4LeakyReLU<IN, HIDDEN, OUT>(m_weights.data(), m_layers.data() + first, in, out)' binds them in the same way
// (layers 'm_layers[first..first+4]', '+ first' is optional): several networks may be stored in one table.
// Weights used with explicit offsets 'LinearForward(m_weights.data(), matOffs, biasOffs, ...)' stay row-major on GPU.

namespace
{
  // 'm_weights.data()' or 'm_layers[i]' ==> 'm_weights' or 'm_layers'; "" if expression is not a member of main class
  //
  std::string MemberVectorName(const clang::Expr* a_expr)
  {
    a_expr = a_expr->IgnoreParenImpCasts();
    if(auto pCall = clang::dyn_cast<clang::CXXMemberCallExpr>(a_expr))
      a_expr = pCall->getImplicitObjectArgument()->IgnoreParenImpCasts();
    else if(auto pOp = clang::dyn_cast<clang::CXXOperatorCallExpr>(a_expr))
    {
      if(pOp->getOperator() == clang::OO_Subscript)
        a_expr = pOp->getArg(0)->IgnoreParenImpCasts();
    }
    auto pMember = clang::dyn_cast<clang::MemberExpr>(a_expr);
    if(pMember == nullptr || !clang::isa<clang::CXXThisExpr>(pMember->getBase()->IgnoreParenImpCasts()))
      return "";
    return pMember->getMemberDecl()->getNameAsString();
  }

  // 'm_layers.data() + first' ==> 'm_layers.data()'; other expressions are returned as is
  //
  const clang::Expr* LayerTableBase(const clang::Expr* a_expr)
  {
    auto pAdd = clang::dyn_cast<clang::BinaryOperator>(a_expr->IgnoreParenImpCasts());
    if(pAdd != nullptr && pAdd->getOpcode() == clang::BO_Add && pAdd->getLHS()->getType()->isPointerType())
      return pAdd->getLHS();
    return a_expr;
  }

  class LiteNNCallsVisitor : public clang::RecursiveASTVisitor<LiteNNCallsVisitor>
  {
  public:
    LiteNNCallsVisitor(const clang::SourceManager& a_sm) : m_sm(a_sm) {}

    bool TraverseNamespaceDecl(clang::NamespaceDecl* a_decl) // implementation of LiteNN itself calls its functions with pointer arguments
    {
      if(a_decl->getName() == "LiteNN")
        return true;
      return clang::RecursiveASTVisitor<LiteNNCallsVisitor>::TraverseNamespaceDecl(a_decl);
    }

    bool VisitCallExpr(clang::CallExpr* call)
    {
      const clang::FunctionDecl* fDecl = call->getDirectCallee();
      if(fDecl == nullptr || fDecl->getQualifiedNameAsString().rfind("LiteNN::", 0) != 0)
        return true;
      const std::string fname = fDecl->getNameAsString();
      if(fname != "LinearForward" && fname != "LinearForward_ReLU" && fname != "MLPForward4LeakyReLU")
        return true;

      const std::string weights = MemberVectorName(call->getArg(0));
      if(weights == "")
      {
        kslicer::PrintError("LiteNN::" + fname + ": weights must be a member vector of main class, 'm_weights.data()'", call->getSourceRange(), m_sm);
        return true;
      }

      if(call->getNumArgs() == 7) // explicit offsets
      {
        if(layersOfWeights.find(weights) != layersOfWeights.end())
          kslicer::PrintError("LiteNN::" + fname + ": weights '" + weights + "' are used both with table of layers and with explicit offsets", call->getSourceRange(), m_sm);
        rowMajorWeights.insert(weights);
        return true;
      }

      const clang::Expr* layersArg = (fname == "MLPForward4LeakyReLU") ? LayerTableBase(call->getArg(1)) : call->getArg(1);
      const std::string layers = MemberVectorName(layersArg);
      if(layers == "")
      {
        kslicer::PrintError("LiteNN::" + fname +
                            (fname == "MLPForward4LeakyReLU" ? ": layers must be a member vector, 'm_layers.data()' or 'm_layers.data() + first'" :
                                                             ": layer must be an element of member vector, 'm_layers[i]'"),
                            call->getSourceRange(), m_sm);
        return true;
      }
      if(rowMajorWeights.count(weights) != 0)
        kslicer::PrintError("LiteNN::" + fname + ": weights '" + weights + "' are used both with table of layers and with explicit offsets", call->getSourceRange(), m_sm);

      auto pLayers  = layersOfWeights.find(weights);
      auto pWeights = weightsOfLayers.find(layers);
      if(pLayers != layersOfWeights.end() && pLayers->second != layers)
        kslicer::PrintError("LiteNN::" + fname + ": weights '" + weights + "' are used with two tables of layers, '" + pLayers->second + "' and '" + layers + "'", call->getSourceRange(), m_sm);
      else if(pWeights != weightsOfLayers.end() && pWeights->second != weights)
        kslicer::PrintError("LiteNN::" + fname + ": table of layers '" + layers + "' is used with two weights vectors, '" + pWeights->second + "' and '" + weights + "'", call->getSourceRange(), m_sm);
      else
      {
        layersOfWeights[weights] = layers;
        weightsOfLayers[layers]  = weights;
      }
      return true;
    }

    kslicer::umap<std::string, std::string> layersOfWeights;
    kslicer::umap<std::string, std::string> weightsOfLayers;
    kslicer::uset<std::string>              rowMajorWeights;

  private:
    const clang::SourceManager& m_sm;
  };
};

void kslicer::MainClassInfo::ProcessNeuralNetworks(clang::ASTContext& a_astContext)
{
  LiteNNCallsVisitor visitor(a_astContext.getSourceManager());
  visitor.TraverseDecl(a_astContext.getTranslationUnitDecl());

  // only members which are used on GPU: calls in code of CPU only should not cause repacking on host
  nnLayersOfWeights.clear();
  for(const auto& nn : visitor.layersOfWeights)
  {
    bool usedOnGPU = false;
    for(const auto& member : dataMembers)
      if(member.name == nn.first && member.isContainer && member.usedInKernel)
        usedOnGPU = true;
    if(usedOnGPU)
      nnLayersOfWeights[nn.first] = nn.second;
  }
}

// LiteNN: a local array 'float a[N]' which is used only by LiteNN functions holds values representable in fp16 (outputs of layers are rounded to fp16,
// ReLU and LeakyReLU keep this property), so in Slang it may be declared as 'CoopVec<half, N>': activations stay in registers between layers.
// The rule is a white list: any other use ('a[i]', passing to another function, a pointer) leaves the array as an array.
//
namespace
{
  bool IsLiteNNFunction(const clang::CallExpr* a_call, std::string* a_name)
  {
    const clang::FunctionDecl* fDecl = a_call->getDirectCallee();
    if(fDecl == nullptr || fDecl->getQualifiedNameAsString().rfind("LiteNN::", 0) != 0)
      return false;
    *a_name = fDecl->getNameAsString();
    return true;
  }

  bool IsConstEqual(const clang::Expr* a_expr, uint32_t a_value, const clang::ASTContext& a_astContext)
  {
    auto value = a_expr->getIntegerConstantExpr(a_astContext);
    return value && value->getExtValue() == int64_t(a_value);
  }

  struct CoopVecUsesVisitor : public clang::RecursiveASTVisitor<CoopVecUsesVisitor>
  {
    CoopVecUsesVisitor(const clang::VarDecl* a_decl, uint32_t a_size, const clang::ASTContext& a_astContext) : m_decl(a_decl), m_size(a_size), m_astContext(a_astContext) {}

    // pass 1: arguments of LiteNN functions where the array is allowed
    bool VisitCallExpr(clang::CallExpr* call)
    {
      std::string fname;
      if(!IsLiteNNFunction(call, &fname))
        return true;
      const unsigned numArgs = call->getNumArgs();
      if((fname == "LinearForward" || fname == "LinearForward_ReLU") && (numArgs == 6 || numArgs == 7))
      {
        AllowArg(call, numArgs - 4, numArgs - 3); // (..., in, inDim, out, outDim)
        AllowArg(call, numArgs - 2, numArgs - 1);
      }
      else if((fname == "ReLU" || fname == "LeakyReLU") && numArgs >= 2)
        AllowArg(call, 0, 1);
      return true;
    }

    void AllowArg(const clang::CallExpr* a_call, unsigned a_arg, unsigned a_sizeArg)
    {
      auto pRef = clang::dyn_cast<clang::DeclRefExpr>(a_call->getArg(a_arg)->IgnoreParenImpCasts());
      if(pRef == nullptr || pRef->getDecl() != m_decl)
        return;
      if(IsConstEqual(a_call->getArg(a_sizeArg), m_size, m_astContext))
        allowed.insert(pRef);
      else
        sizeMismatch.insert(pRef);
    }

    const clang::VarDecl*   m_decl;
    uint32_t                m_size;
    const clang::ASTContext& m_astContext;
    std::set<const clang::DeclRefExpr*> allowed;      // used only for search, never iterated
    std::set<const clang::DeclRefExpr*> sizeMismatch;
  };

  struct ArrayRefsVisitor : public clang::RecursiveASTVisitor<ArrayRefsVisitor>
  {
    ArrayRefsVisitor(const clang::VarDecl* a_decl) : m_decl(a_decl) {}
    bool VisitDeclRefExpr(clang::DeclRefExpr* ref)
    {
      if(ref->getDecl() == m_decl)
        refs.push_back(ref); // in order of traversal, i.e. in order of source code
      return true;
    }
    const clang::VarDecl* m_decl;
    std::vector<const clang::DeclRefExpr*> refs;
  };

  // why 'a_ref' prevents conversion: 'element access', 'passed to function 'f'', ...
  std::string DescribeUse(const clang::DeclRefExpr* a_ref, const CoopVecUsesVisitor& a_uses, const clang::ASTContext& a_astContext)
  {
    if(a_uses.sizeMismatch.count(a_ref) != 0)
      return "size of LiteNN function argument is not equal to the size of array";
    clang::DynTypedNode node = clang::DynTypedNode::create(*a_ref);
    while(true)
    {
      auto parents = const_cast<clang::ASTContext&>(a_astContext).getParents(node);
      if(parents.empty())
        return "unknown use";
      node = parents[0];
      if(node.get<clang::ImplicitCastExpr>() != nullptr || node.get<clang::ParenExpr>() != nullptr)
        continue;
      if(node.get<clang::ArraySubscriptExpr>() != nullptr)
        return "element access";
      if(auto pCall = node.get<clang::CallExpr>())
      {
        const clang::FunctionDecl* fDecl = pCall->getDirectCallee();
        return "passed to function '" + (fDecl != nullptr ? fDecl->getQualifiedNameAsString() : std::string("?")) + "'";
      }
      return "used in expression";
    }
  }
};

bool kslicer::IsLiteNNCoopVecArray(const clang::VarDecl* a_decl, const clang::ASTContext& a_astContext, uint32_t* a_size, std::string* a_reason)
{
  *a_reason = "";
  if(clang::isa<clang::ParmVarDecl>(a_decl) || !a_decl->isLocalVarDecl() || a_decl->isStaticLocal() || a_decl->hasInit())
    return false;
  auto pArray = clang::dyn_cast<clang::ConstantArrayType>(a_decl->getType().getCanonicalType().getTypePtr());
  if(pArray == nullptr || !pArray->getElementType()->isSpecificBuiltinType(clang::BuiltinType::Float) || a_decl->getType().isConstQualified())
    return false;
  auto pFunc = clang::dyn_cast_or_null<clang::FunctionDecl>(a_decl->getParentFunctionOrMethod());
  if(pFunc == nullptr || pFunc->getBody() == nullptr)
    return false;
  *a_size = uint32_t(pArray->getSize().getZExtValue());

  CoopVecUsesVisitor uses(a_decl, *a_size, a_astContext);
  uses.TraverseStmt(pFunc->getBody());
  if(uses.allowed.empty() && uses.sizeMismatch.empty()) // not used by LiteNN functions: not a candidate
    return false;

  ArrayRefsVisitor refs(a_decl);
  refs.TraverseStmt(pFunc->getBody());
  const clang::SourceManager& sm = a_astContext.getSourceManager();
  for(const clang::DeclRefExpr* ref : refs.refs)
  {
    if(uses.allowed.count(ref) != 0)
      continue;
    const clang::PresumedLoc loc = sm.getPresumedLoc(ref->getBeginLoc());
    std::string place = loc.isValid() ? (std::string(llvm::sys::path::filename(loc.getFilename())) + ":" + std::to_string(loc.getLine())) : std::string("?");
    *a_reason = DescribeUse(ref, uses, a_astContext) + " at " + place;
    return false;
  }
  return true;
}
