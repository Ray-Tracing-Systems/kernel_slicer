#include "kslicer.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ParentMapContext.h"
#include "llvm/Support/Path.h"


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
// The rule is a white list, every use of the array must be one of:
//   1. input or output of 'LinearForward/LinearForward_ReLU', data of 'ReLU/LeakyReLU' with a constant size <= N (only the first elements are used);
//   2. reading an element 'a[i]';
//   3. an argument of a function whose parameter ('float* p', 'const float* p', 'float p[N]') is converted too.
// A parameter is converted if all calls of the function pass converted arrays of the same size N and its uses inside the function follow the same rule.
// So the analysis is done once for the whole translation unit, removing candidates until nothing changes. Any other use ('a[i] = x', a pointer,
// another function) leaves the array as an array: the code is correct, but slower.
//
namespace
{
  std::string PlaceInSource(clang::SourceLocation a_loc, const clang::SourceManager& a_sm)
  {
    const clang::PresumedLoc loc = a_sm.getPresumedLoc(a_loc);
    return loc.isValid() ? (std::string(llvm::sys::path::filename(loc.getFilename())) + ":" + std::to_string(loc.getLine())) : std::string("?");
  }

  bool IsLibraryFunction(const clang::FunctionDecl* a_func)
  {
    const std::string name = a_func->getQualifiedNameAsString();
    return name.rfind("LiteNN::", 0) == 0 || name.rfind("LiteMath::", 0) == 0 || name.rfind("std::", 0) == 0;
  }

  bool IsFloatType(clang::QualType a_type) { return a_type->isSpecificBuiltinType(clang::BuiltinType::Float); }

  // one use of an array or a parameter; does not depend on the state of other candidates
  struct CoopVecUse
  {
    enum KIND { LITENN, READ, CALL, OTHER };
    KIND                        kind  = OTHER;
    uint32_t                    dim   = 0;        // LITENN: size argument of the call
    const clang::ParmVarDecl*   param = nullptr;  // CALL: parameter of the definition of the called function
    bool                        liteNN = false;   // argument of a LiteNN function evaluated in kernels (not 'AppendLayer' on host)
    std::string                 what;             // description for the log
    clang::SourceLocation       loc;
  };

  struct CoopVecCandidate
  {
    const clang::ValueDecl*    decl = nullptr;    // local array or parameter
    const clang::FunctionDecl* func = nullptr;    // function of the parameter, nullptr for a local array
    uint32_t                   size = 0;          // N; for a parameter it is found from calls, 0 while unknown
    bool                       alive   = true;
    bool                       related = false;   // used by LiteNN functions directly or through calls
    std::string                reason;
    std::vector<const clang::DeclRefExpr*> refs;  // in order of source code
    std::vector<CoopVecUse>                uses;
    std::vector<const clang::Expr*>        args;  // parameter: arguments of all calls of its function
  };

  struct CoopVecCollector : public clang::RecursiveASTVisitor<CoopVecCollector>
  {
    bool VisitFunctionDecl(clang::FunctionDecl* f)
    {
      if(!f->doesThisDeclarationHaveABody() || f->isDependentContext() || IsLibraryFunction(f))
        return true;
      for(unsigned i = 0; i < f->getNumParams(); i++)
      {
        const clang::ParmVarDecl* p = f->getParamDecl(i);
        if(p->getType()->isPointerType() && IsFloatType(p->getType()->getPointeeType()))
          Add(p, f, 0);
      }
      return true;
    }

    bool VisitVarDecl(clang::VarDecl* v)
    {
      if(clang::isa<clang::ParmVarDecl>(v) || !v->isLocalVarDecl() || v->isStaticLocal() || v->hasInit() || v->getDeclContext()->isDependentContext())
        return true;
      auto pFunc = clang::dyn_cast_or_null<clang::FunctionDecl>(v->getParentFunctionOrMethod());
      auto pArray = clang::dyn_cast<clang::ConstantArrayType>(v->getType().getCanonicalType().getTypePtr());
      if(pFunc == nullptr || IsLibraryFunction(pFunc) || pArray == nullptr || !IsFloatType(pArray->getElementType()) || pArray->getElementType().isConstQualified())
        return true;
      Add(v, nullptr, uint32_t(pArray->getSize().getZExtValue()));
      return true;
    }

    bool VisitDeclRefExpr(clang::DeclRefExpr* e)
    {
      auto p = index.find(e->getDecl());
      if(p != index.end())
        all[p->second].refs.push_back(e);
      return true;
    }

    bool VisitCallExpr(clang::CallExpr* c)
    {
      if(!clang::isa<clang::CXXOperatorCallExpr>(c))
        calls.push_back(c);
      return true;
    }

    void Add(const clang::ValueDecl* a_decl, const clang::FunctionDecl* a_func, uint32_t a_size)
    {
      CoopVecCandidate c;
      c.decl = a_decl;
      c.func = a_func;
      c.size = a_size;
      index[a_decl] = all.size();
      all.push_back(c);
    }

    std::vector<CoopVecCandidate>                 all;    // in order of source code
    kslicer::umap<const clang::Decl*, size_t>      index;  // used only for search
    std::vector<const clang::CallExpr*>           calls;
  };

  CoopVecUse ClassifyUse(const clang::DeclRefExpr* a_ref, const clang::ASTContext& a_astContext)
  {
    CoopVecUse use;
    use.loc = a_ref->getBeginLoc();
    clang::DynTypedNode child = clang::DynTypedNode::create(*a_ref);
    while(true)
    {
      auto parents = const_cast<clang::ASTContext&>(a_astContext).getParents(child);
      if(parents.empty())
      {
        use.what = "unknown use";
        return use;
      }
      const clang::DynTypedNode node = parents[0];
      if(node.get<clang::ImplicitCastExpr>() != nullptr || node.get<clang::ParenExpr>() != nullptr)
      {
        child = node;
        continue;
      }

      if(auto pSubscript = node.get<clang::ArraySubscriptExpr>())
      {
        if(pSubscript->getBase()->IgnoreParenImpCasts() != a_ref)
          use.what = "used as an index";
        else
        {
          auto up = const_cast<clang::ASTContext&>(a_astContext).getParents(*pSubscript);
          while(!up.empty() && up[0].get<clang::ParenExpr>() != nullptr)
            up = const_cast<clang::ASTContext&>(a_astContext).getParents(up[0]);
          auto pCast = up.empty() ? nullptr : up[0].get<clang::ImplicitCastExpr>();
          if(pCast != nullptr && pCast->getCastKind() == clang::CK_LValueToRValue)
            use.kind = CoopVecUse::READ;
          else
            use.what = "element is written or its address is taken";
        }
        return use;
      }

      if(auto pCall = node.get<clang::CallExpr>())
      {
        const clang::FunctionDecl* fDecl = pCall->getDirectCallee();
        unsigned argId = pCall->getNumArgs();
        for(unsigned k = 0; k < pCall->getNumArgs(); k++)
          if(pCall->getArg(k)->IgnoreParenImpCasts() == a_ref)
            argId = k;
        if(fDecl == nullptr || argId == pCall->getNumArgs() || clang::isa<clang::CXXOperatorCallExpr>(pCall))
        {
          use.what = "used in a call expression";
          return use;
        }
        const std::string fname = fDecl->getNameAsString();
        use.what = "passed to function '" + fDecl->getQualifiedNameAsString() + "'";
        if(fDecl->getQualifiedNameAsString().rfind("LiteNN::", 0) == 0)
        {
          use.liteNN = (fname == "LinearForward" || fname == "LinearForward_ReLU" || fname == "ReLU" || fname == "LeakyReLU" || fname == "MLPForward4LeakyReLU");
          const unsigned numArgs = pCall->getNumArgs();
          int sizeArg = -1;
          if((fname == "LinearForward" || fname == "LinearForward_ReLU") && (numArgs == 6 || numArgs == 7) && (argId == numArgs - 4 || argId == numArgs - 2))
            sizeArg = int(argId) + 1; // (..., in, inDim, out, outDim)
          else if((fname == "ReLU" || fname == "LeakyReLU") && argId == 0 && numArgs >= 2)
            sizeArg = 1;
          auto dim = (sizeArg >= 0) ? pCall->getArg(sizeArg)->getIntegerConstantExpr(a_astContext) : std::nullopt;
          if(dim)
          {
            use.kind = CoopVecUse::LITENN;
            use.dim  = uint32_t(dim->getExtValue());
          }
          return use;
        }
        const clang::FunctionDecl* def = nullptr;
        if(fDecl->hasBody(def) && argId < def->getNumParams())
        {
          use.kind  = CoopVecUse::CALL;
          use.param = def->getParamDecl(argId);
        }
        return use;
      }

      use.what = "used in an expression";
      return use;
    }
  }
};

void kslicer::MainClassInfo::AnalyzeLiteNNCoopVecArrays(const clang::ASTContext& a_astContext)
{
  nnCoopVecAnalyzed = true;
  nnCoopVecDecls.clear();
  if(!liteNNCoopVec)
    return;

  CoopVecCollector col;
  col.TraverseDecl(const_cast<clang::ASTContext&>(a_astContext).getTranslationUnitDecl());
  auto& all = col.all;
  auto find = [&](const clang::Decl* a_decl) -> CoopVecCandidate* { auto p = col.index.find(a_decl); return (p == col.index.end()) ? nullptr : &all[p->second]; };
  auto findArg = [&](const clang::Expr* a_arg) -> CoopVecCandidate* { auto pRef = clang::dyn_cast<clang::DeclRefExpr>(a_arg->IgnoreParenImpCasts()); return (pRef == nullptr) ? nullptr : find(pRef->getDecl()); };

  const clang::SourceManager& sm = a_astContext.getSourceManager();
  for(auto& c : all)
    for(auto ref : c.refs)
      c.uses.push_back(ClassifyUse(ref, a_astContext));
  for(const clang::CallExpr* call : col.calls) // arguments of calls for parameters
  {
    const clang::FunctionDecl* fDecl = call->getDirectCallee();
    const clang::FunctionDecl* def   = nullptr;
    if(fDecl == nullptr || !fDecl->hasBody(def))
      continue;
    for(unsigned k = 0; k < call->getNumArgs() && k < def->getNumParams(); k++)
      if(auto pParam = find(def->getParamDecl(k)))
        pParam->args.push_back(call->getArg(k));
  }

  auto kill = [](CoopVecCandidate& c, const std::string& a_reason) { c.alive = false; c.reason = a_reason; return true; };

  bool changed = true;
  while(changed)
  {
    changed = false;

    // sizes of parameters: all calls pass converted arrays of the same size
    bool sizesChanged = true;
    while(sizesChanged)
    {
      sizesChanged = false;
      for(auto& c : all)
      {
        if(!c.alive || c.func == nullptr || c.size != 0)
          continue;
        if(c.args.empty())
        {
          sizesChanged = changed = kill(c, "the function is not called");
          continue;
        }
        uint32_t size = 0;
        bool     unknown = false;
        for(const clang::Expr* arg : c.args)
        {
          const CoopVecCandidate* pArg = findArg(arg);
          if(pArg == nullptr || !pArg->alive)
          {
            sizesChanged = changed = kill(c, "argument '" + kslicer::GetRangeSourceCode(arg->getSourceRange(), sm) + "' at " + PlaceInSource(arg->getBeginLoc(), sm) + " is not a cooperative vector");
            break;
          }
          if(pArg->size == 0)
            unknown = true;
          else if(size != 0 && pArg->size != size)
          {
            sizesChanged = changed = kill(c, "arrays of different sizes are passed, at " + PlaceInSource(arg->getBeginLoc(), sm));
            break;
          }
          else
            size = pArg->size;
        }
        if(c.alive && !unknown)
        {
          c.size = size;
          sizesChanged = true;
        }
      }
    }
    for(auto& c : all)
      if(c.alive && c.size == 0)
        changed = kill(c, "size of the array is unknown (cyclic calls)");

    // uses
    for(auto& c : all)
    {
      if(!c.alive)
        continue;
      for(const auto& use : c.uses)
      {
        bool ok = false;
        std::string what = use.what;
        if(use.kind == CoopVecUse::READ)
          ok = true;
        else if(use.kind == CoopVecUse::LITENN)
        {
          ok = (use.dim <= c.size);
          if(!ok)
            what = "size " + std::to_string(use.dim) + " in LiteNN call is larger than the array";
        }
        else if(use.kind == CoopVecUse::CALL)
        {
          const CoopVecCandidate* pParam = find(use.param);
          ok = (pParam != nullptr && pParam->alive && pParam->size == c.size);
          if(pParam != nullptr && pParam->alive && pParam->size != c.size)
            what += " which takes arrays of size " + std::to_string(pParam->size);
          else if(pParam != nullptr && !pParam->alive && pParam->reason != "")
            what += ", its parameter '" + pParam->decl->getNameAsString() + "' is not converted";
        }
        if(!ok)
        {
          changed = kill(c, what + " at " + PlaceInSource(use.loc, sm));
          break;
        }
      }
    }
  }

  // report only candidates related to LiteNN: used by LiteNN functions directly or through calls of functions
  for(auto& c : all)
    for(const auto& use : c.uses)
      if(use.liteNN)
        c.related = true;
  bool relatedChanged = true;
  while(relatedChanged)
  {
    relatedChanged = false;
    for(auto& c : all)
    {
      bool related = c.related;
      for(const auto& use : c.uses)
        if(use.kind == CoopVecUse::CALL && find(use.param) != nullptr && find(use.param)->related)
          related = true;
      for(const clang::Expr* arg : c.args)
        if(findArg(arg) != nullptr && findArg(arg)->related)
          related = true;
      if(related != c.related)
      {
        c.related = true;
        relatedChanged = true;
      }
    }
  }

  for(const auto& c : all)
  {
    if(!c.related)
      continue;
    const std::string name = (c.func == nullptr) ? "'" + c.decl->getNameAsString() + "'" : "parameter '" + c.decl->getNameAsString() + "' of '" + c.func->getNameAsString() + "'";
    if(c.alive)
    {
      nnCoopVecDecls[c.decl] = c.size;
      std::cout << "  [LiteNN]: " << name << " (" << PlaceInSource(c.decl->getLocation(), sm) << ") is a cooperative vector of size " << c.size << std::endl;
    }
    else
      std::cout << "  [LiteNN]: " << name << " (" << PlaceInSource(c.decl->getLocation(), sm) << ") stays an array: " << c.reason << std::endl;
  }
}

uint32_t kslicer::MainClassInfo::LiteNNCoopVecSize(const clang::ValueDecl* a_decl, const clang::ASTContext& a_astContext)
{
  if(!nnCoopVecAnalyzed)
    AnalyzeLiteNNCoopVecArrays(a_astContext);
  if(auto pParam = clang::dyn_cast<clang::ParmVarDecl>(a_decl)) // parameter of declaration ==> parameter of definition
  {
    auto pFunc = clang::dyn_cast_or_null<clang::FunctionDecl>(pParam->getDeclContext());
    const clang::FunctionDecl* def = nullptr;
    if(pFunc != nullptr && pFunc->hasBody(def) && pParam->getFunctionScopeIndex() < def->getNumParams())
      a_decl = def->getParamDecl(pParam->getFunctionScopeIndex());
  }
  auto p = nnCoopVecDecls.find(a_decl);
  return (p == nnCoopVecDecls.end()) ? 0 : p->second;
}
