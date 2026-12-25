#ifndef KSLICER_CLANG_COMPAT_H
#define KSLICER_CLANG_COMPAT_H

// Compatibility layer between LLVM/Clang 17 (default) and LLVM/Clang 22.1 (-DUSE_LLVM22=ON).

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Type.h"
#include "llvm/Support/Casting.h"

namespace kslicer
{
  /// Replacement for clang::TypeDecl::getTypeForDecl().
  /// In Clang 22 getTypeForDecl() is no longer available for TagDecl (struct/class/union/enum);
  /// the type must be obtained from ASTContext instead.
  inline const clang::Type* GetTypeForDecl(const clang::TypeDecl* a_decl)
  {
    if(a_decl == nullptr)
      return nullptr;
#ifdef KSLICER_USE_LLVM22
    if(const auto* tagDecl = llvm::dyn_cast<clang::TagDecl>(a_decl))
      return tagDecl->getASTContext().getCanonicalTagType(tagDecl).getTypePtr();
#endif
    return a_decl->getTypeForDecl();
  }

  /// Replacement for clang::ASTContext::getRecordType(), removed in Clang 22.
  inline clang::QualType GetRecordType(const clang::ASTContext& a_astContext, const clang::RecordDecl* a_record)
  {
#ifdef KSLICER_USE_LLVM22
    return a_astContext.getCanonicalTagType(a_record);
#else
    return a_astContext.getRecordType(a_record);
#endif
  }

  /// Replacement for clang::FunctionDecl::isPure(), renamed to isPureVirtual() in Clang 18.
  inline bool IsPureVirtual(const clang::FunctionDecl* a_func)
  {
#ifdef KSLICER_USE_LLVM22
    return a_func->isPureVirtual();
#else
    return a_func->isPure();
#endif
  }
}

#endif
