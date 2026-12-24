#ifndef KSLICER_CLASS_GEN
#define KSLICER_CLASS_GEN

#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Rewrite/Frontend/Rewriters.h"
#include "clang/Rewrite/Core/Rewriter.h"

#include "clang/Frontend/CompilerInstance.h"
#include "clang/Lex/Lexer.h"

#include "kslicer.h"

#include <string>
#include <vector>
#include "kslicer_containers.h"
#include <sstream>
#include <iostream>

namespace kslicer
{
  using namespace llvm;
  using namespace clang;

  class MainFunctionRewriterVulkan : public RecursiveASTVisitor<MainFunctionRewriterVulkan>
  {
  public:
    
    MainFunctionRewriterVulkan(Rewriter &R, const clang::CompilerInstance& a_compiler, MainFuncInfo& a_mainFunc, const std::vector<InOutVarInfo>& a_args, MainClassInfo* a_pCodeInfo) : 
                               m_rewriter(R), m_compiler(a_compiler), m_sm(R.getSourceMgr()), 
                               m_mainFuncName(a_mainFunc.Name), m_mainFuncLocals(a_mainFunc.Locals),
                               m_pCodeInfo(a_pCodeInfo), m_allClassMembers(a_pCodeInfo->allDataMembers), allDescriptorSetsInfo(a_pCodeInfo->allDescriptorSetsInfo),
                               m_kernels(a_pCodeInfo->kernels), m_mainFunc(a_mainFunc)
    { 
      for(const auto& arg : a_args) 
        m_argsOfMainFunc[arg.name] = arg;

      m_pRewrittenNodes = std::make_shared< kslicer::uset<uint64_t> > ();
    }
    
    bool VisitCXXMethodDecl(CXXMethodDecl* f);
    bool VisitCXXMemberCallExpr(CXXMemberCallExpr* f);
    bool VisitCallExpr(CallExpr* f);
    bool VisitIfStmt(IfStmt* ifExpr);
    bool VisitMemberExpr(MemberExpr* expr);
  
    std::string                               mainFuncCmdName;
    kslicer::umap<std::string, uint32_t> dsIdBySignature;

  private:

    std::vector<ArgReferenceOnCall> ExtractArgumentsOfAKernelCall(CallExpr* f, const MainFuncInfo& a_controlFunc);
    std::string MakeKernelCallCmdString(CXXMemberCallExpr* f);
    std::string MakeKernelCallCmdString(CXXMemberCallExpr* f, const std::string& a_kernelName);
    std::string MakeServiceKernelCallCmdString(CallExpr* call, const std::string& a_name);
    std::string MakeServiceKernelCallCmdStringImpl(CallExpr* call, const std::string& a_name);
    std::string MakeGraphicsCommandCmdString(CallExpr* call, const GPCommand& a_cmd); ///<! LiteRS commands, see graphics_pipeline.cpp

    Rewriter&                      m_rewriter;
    const clang::CompilerInstance& m_compiler;
    const clang::SourceManager&    m_sm;

  public:

    std::string                                              m_mainFuncName;
    const kslicer::umap<std::string, DataLocalVarInfo>& m_mainFuncLocals;
    MainClassInfo*                                           m_pCodeInfo = nullptr;
    kslicer::umap<std::string, DataMemberInfo>&         m_allClassMembers;
    std::vector< KernelCallInfo >&                           allDescriptorSetsInfo;

  private:
    
    kslicer::umap<std::string, KernelInfo>&       m_kernels;
    kslicer::umap<std::string, InOutVarInfo>      m_argsOfMainFunc;
    MainFuncInfo&                                      m_mainFunc;
    std::shared_ptr< kslicer::uset<uint64_t> >    m_pRewrittenNodes;

    void ReplaceText(clang::SourceRange a_range, const std::string& a_text);
    bool WasNotRewrittenYet(const clang::Stmt* expr) const;
    void MarkRewritten(const clang::Stmt* expr);
    std::string RecursiveRewrite(const clang::Stmt* expr);
  };

  class MainFunctionRewriterWGPU : public RecursiveASTVisitor<MainFunctionRewriterWGPU>
  {
  public:
    
    MainFunctionRewriterWGPU(Rewriter &R, const clang::CompilerInstance& a_compiler, MainFuncInfo& a_mainFunc, const std::vector<InOutVarInfo>& a_args, MainClassInfo* a_pCodeInfo) : 
                             m_rewriter(R), m_compiler(a_compiler), m_sm(R.getSourceMgr()), 
                             m_mainFuncName(a_mainFunc.Name), m_mainFuncLocals(a_mainFunc.Locals),
                             m_pCodeInfo(a_pCodeInfo), m_allClassMembers(a_pCodeInfo->allDataMembers), allDescriptorSetsInfo(a_pCodeInfo->allDescriptorSetsInfo),
                             m_kernels(a_pCodeInfo->kernels), m_mainFunc(a_mainFunc)
    { 
      for(const auto& arg : a_args) 
        m_argsOfMainFunc[arg.name] = arg;

      m_pRewrittenNodes = std::make_shared< kslicer::uset<uint64_t> > ();
    }
    
    bool VisitCXXMethodDecl(CXXMethodDecl* f);
    bool VisitCXXMemberCallExpr(CXXMemberCallExpr* f);
    bool VisitCallExpr(CallExpr* f);
    bool VisitMemberExpr(MemberExpr* expr);
  
    std::string                                              mainFuncCmdName;
    kslicer::umap<std::string, uint32_t>                dsIdBySignature;

  private:

    std::vector<ArgReferenceOnCall> ExtractArgumentsOfAKernelCall(CallExpr* f, const MainFuncInfo& a_controlFunc); //  const std::unordered_set<std::string>& a_excludeList);
    std::string MakeKernelCallCmdString(CXXMemberCallExpr* f);
    std::string MakeServiceKernelCallCmdString(CallExpr* call, const std::string& a_name);

    Rewriter&                      m_rewriter;
    const clang::CompilerInstance& m_compiler;
    const clang::SourceManager&    m_sm;

  public:

    std::string                                              m_mainFuncName;
    const kslicer::umap<std::string, DataLocalVarInfo>& m_mainFuncLocals;
    MainClassInfo*                                           m_pCodeInfo = nullptr;
    kslicer::umap<std::string, DataMemberInfo>&         m_allClassMembers;
    std::vector< KernelCallInfo >&                           allDescriptorSetsInfo;

  private:
    
    kslicer::umap<std::string, KernelInfo>&       m_kernels;
    kslicer::umap<std::string, InOutVarInfo>      m_argsOfMainFunc;
    MainFuncInfo&                                      m_mainFunc;
    std::shared_ptr< kslicer::uset<uint64_t> >    m_pRewrittenNodes;
    kslicer::umap<uint64_t, std::string>          m_workAround;

    void ReplaceTextOrWorkAround(clang::SourceRange a_range, const std::string& a_text);
    bool WasNotRewrittenYet(const clang::Stmt* expr) const;
    void MarkRewritten(const clang::Stmt* expr);
    std::string RecursiveRewrite(const clang::Stmt* expr);
  };

  class MainFunctionRewriterCUDA : public RecursiveASTVisitor<MainFunctionRewriterCUDA>
  {
  public:
    
    MainFunctionRewriterCUDA(Rewriter &R, const clang::CompilerInstance& a_compiler, MainFuncInfo& a_mainFunc, const std::vector<InOutVarInfo>& a_args, MainClassInfo* a_pCodeInfo) : 
                             m_rewriter(R), m_compiler(a_compiler), m_sm(R.getSourceMgr()), m_pCodeInfo(a_pCodeInfo), m_pFunc(a_mainFunc.Node), m_pMainFunc(&a_mainFunc) {}

    MainClassInfo*   m_pCodeInfo = nullptr;

    bool shouldTraversePostOrder() const { return true; } // arguments of 'memcpy' are rewritten before the call
    bool VisitCXXMemberCallExpr(clang::CXXMemberCallExpr* f);
    bool VisitCallExpr(clang::CallExpr* f);  
    bool VisitVarDecl(clang::VarDecl* a_var);
    bool VisitDeclStmt(clang::DeclStmt* a_decl);         // RTV
    bool VisitUnaryOperator(clang::UnaryOperator* a_op); // RTV
    bool VisitIfStmt(clang::IfStmt* a_if);               // RTV

  private:
    bool PassedToKernel(const clang::VarDecl* a_var) const;
    bool IsWaveRTV() const; ///<! RTV control function with '-megakernel 0': executed on the host for all threads at once
    bool IsKernelRTV(const clang::CXXMemberCallExpr* a_call) const;
    const clang::VarDecl* PayloadVar(const clang::Expr* a_expr) const;
    bool UsesPayload(const clang::Stmt* a_stmt) const;
    std::string ThreadFlagsOfCall(const clang::CXXMemberCallExpr* a_call) const;
    MainFuncInfo*                  m_pMainFunc = nullptr;
    std::string DevNamespace() const { return m_pCodeInfo->mainClassName + m_pCodeInfo->mainClassSuffix + "_DEV"; }
    std::string StreamArg()      const { return m_pCodeInfo->cudaAsync ? ", m_currStream" : ""; } ///<! the last argument of runtime calls ('-cuda_async 1')
    std::string StreamFirstArg() const { return m_pCodeInfo->cudaAsync ? "m_currStream, " : ""; } ///<! the first argument of launch functions
    std::string MakeGraphicsCommandString(const clang::CallExpr* a_call, const kslicer::GPCommand& a_cmd); ///<! LiteRS command ==> calls of functions of the host class
    const clang::CXXMethodDecl*    m_pFunc = nullptr;

    Rewriter&                      m_rewriter;
    const clang::CompilerInstance& m_compiler;
    const clang::SourceManager&    m_sm;
  };
  
  std::string GetControlFuncDeclWGPU(const clang::FunctionDecl* fDecl, clang::CompilerInstance& compiler);
  std::string GetControlFuncDeclVulkan(const clang::FunctionDecl* fDecl, clang::CompilerInstance& compiler);
  std::string GetControlFuncDeclCUDA(const clang::FunctionDecl* fDecl, clang::CompilerInstance& compiler, bool a_gpuSuffix = false);
  std::vector<std::string> GetLiteMathNamesCUDA(const clang::ASTContext& a_ctx, const kslicer::uset<std::string>& a_userNames, const std::string& a_namespace = "LiteMath");
  std::string              GetLiteNNHeaderCUDA(const clang::CompilerInstance& a_compiler);
  std::vector<std::string> GetNamespaceAliasesCUDA(const clang::ASTContext& a_ctx); ///<! 'namespace lm = LiteMath;' of user code
  std::vector<std::string> GetStdMathNamesCUDA(const clang::ASTContext& a_ctx, const std::vector<std::string>& a_liteMathNames);
  std::vector<nlohmann::json> ExtractUserDefinesCUDA(const clang::CompilerInstance& a_compiler, kslicer::MainClassInfo& a_codeInfo);
  nlohmann::json GetHierarchiesCUDA(const clang::CompilerInstance& a_compiler, const kslicer::MainClassInfo& a_codeInfo); ///<! virtual functions: dispatch by tag

  std::vector<InOutVarInfo> ListParamsOfMainFunc(const CXXMethodDecl* a_node, const clang::CompilerInstance& compiler);
  void ObtainKernelsDecl(kslicer::umap<std::string, KernelInfo>& a_kernelsData, const clang::CompilerInstance& compiler, const std::string& a_mainClassName, const MainClassInfo& a_codeInfo);
}

#endif
