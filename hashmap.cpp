#include "kslicer.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/RecordLayout.h"
#include "clang/AST/ExprCXX.h"

#include <iostream>
#include <sstream>
#include <functional>

// std::unordered_map<Key,X> as class member becomes single GPU buffer of slots:
//
//   struct HashMapSlot_m_items { X val; Key key; uint _pad[N]; };
//
// 'val' is placed first, so it has offset 0 both in C++ and in std430;
// 'key' has offset sizeof(X); explicit '_pad' makes slot size the same in C++ and in std430.
// Open addressing with linear probing, capacity is power of 2, empty slot has 'key == sentinel'.

kslicer::umap<std::string, size_t> ListPredefinedAligmentTypes(); // extractor.cpp

bool kslicer::IsHashMapContainer(const std::string& a_typeName)
{
  return (a_typeName == "unordered_map") || (a_typeName == "std::unordered_map");
}

static const clang::ClassTemplateSpecializationDecl* GetHashMapDecl(const clang::DeclContext* a_ctx)
{
  if(a_ctx == nullptr)
    return nullptr;
  auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(a_ctx);
  if(specDecl == nullptr || !kslicer::IsHashMapContainer(specDecl->getNameAsString()))
    return nullptr;
  return specDecl;
}

bool kslicer::IsHashMapType(clang::QualType a_qt)
{
  const clang::QualType qt = a_qt.getNonReferenceType().getCanonicalType();
  return GetHashMapDecl(qt->getAsCXXRecordDecl()) != nullptr;
}

bool kslicer::IsHashMapIteratorType(clang::QualType a_qt)
{
  const clang::QualType qt = a_qt.getNonReferenceType().getCanonicalType();
  const clang::CXXRecordDecl* recordDecl = qt->getAsCXXRecordDecl();
  if(recordDecl == nullptr)
    return false;
  const std::string name = recordDecl->getNameAsString();
  if(name != "iterator" && name != "const_iterator")
    return false;
  return GetHashMapDecl(recordDecl->getParent()) != nullptr;
}

std::string kslicer::HashMapSlotTypeName(const std::string& a_mapName) { return "HashMapSlot_" + a_mapName; }
std::string kslicer::HashMapFuncName(const std::string& a_mapName, const std::string& a_func) { return "hmap_" + a_mapName + "_" + a_func; }

static const clang::Expr* RemoveTemporaries(const clang::Expr* a_expr)
{
  const clang::Expr* expr = a_expr;
  while(expr != nullptr)
  {
    const clang::Expr* next = nullptr;
    if(auto e = clang::dyn_cast<clang::ExprWithCleanups>(expr))
      next = e->getSubExpr();
    else if(auto e = clang::dyn_cast<clang::MaterializeTemporaryExpr>(expr))
      next = e->getSubExpr();
    else if(auto e = clang::dyn_cast<clang::CXXBindTemporaryExpr>(expr))
      next = e->getSubExpr();
    else if(auto e = clang::dyn_cast<clang::ImplicitCastExpr>(expr))
      next = e->getSubExpr();
    else if(auto e = clang::dyn_cast<clang::ParenExpr>(expr))
      next = e->getSubExpr();
    else if(auto e = clang::dyn_cast<clang::CXXConstructExpr>(expr)) // copy of iterator, conversion of iterator to const_iterator
    {
      if(e->getNumArgs() == 1)
        next = e->getArg(0);
    }
    if(next == nullptr)
      break;
    expr = next;
  }
  return expr;
}

std::string kslicer::GetHashMapNameFromExpr(const clang::Expr* a_expr)
{
  const clang::Expr* expr = RemoveTemporaries(a_expr);
  if(expr == nullptr)
    return "";

  if(auto memberExpr = clang::dyn_cast<clang::MemberExpr>(expr))  // 'm_items' (i.e. 'this->m_items')
  {
    if(IsHashMapType(memberExpr->getType()))
      return memberExpr->getMemberDecl()->getNameAsString();
  }
  else if(auto call = clang::dyn_cast<clang::CXXMemberCallExpr>(expr)) // 'm_items.find(key)' or 'm_items.end()'
  {
    if(IsHashMapIteratorType(call->getType()))
      return GetHashMapNameFromExpr(call->getImplicitObjectArgument());
  }
  else if(auto declRef = clang::dyn_cast<clang::DeclRefExpr>(expr)) // 'it' declared as 'auto it = m_items.find(key)'
  {
    auto varDecl = clang::dyn_cast<clang::VarDecl>(declRef->getDecl());
    if(varDecl != nullptr && IsHashMapIteratorType(varDecl->getType()) && varDecl->hasInit())
      return GetHashMapNameFromExpr(varDecl->getInit());
  }

  return "";
}

const clang::CXXOperatorCallExpr* kslicer::GetHashMapSubscript(const clang::Expr* a_expr)
{
  const clang::Expr* expr = a_expr;
  while(expr != nullptr)
  {
    expr = expr->IgnoreParenImpCasts();
    if(auto memberExpr = clang::dyn_cast<clang::MemberExpr>(expr)) // 'm_items[key].val.x'
    {
      expr = memberExpr->getBase();
      continue;
    }
    break;
  }

  auto opCall = clang::dyn_cast_or_null<clang::CXXOperatorCallExpr>(expr);
  if(opCall == nullptr || opCall->getOperator() != clang::OO_Subscript || opCall->getNumArgs() != 2)
    return nullptr;
  if(GetHashMapNameFromExpr(opCall->getArg(0)) == "")
    return nullptr;
  return opCall;
}

size_t kslicer::GetStd430Alignment(clang::QualType a_qt, const clang::ASTContext& a_astContext)
{
  static const auto predefined = ListPredefinedAligmentTypes();

  const clang::QualType qt = a_qt.getCanonicalType();
  const std::string typeName = kslicer::CleanTypeName(qt.getAsString());
  auto pFound = predefined.find(typeName);
  if(pFound != predefined.end())
    return pFound->second;

  if(auto arrayType = clang::dyn_cast<clang::ConstantArrayType>(qt.getTypePtr()))
    return GetStd430Alignment(arrayType->getElementType(), a_astContext);

  if(auto recordDecl = qt->getAsRecordDecl())
  {
    size_t maxAlign = 4;
    for(auto field : recordDecl->fields())
      maxAlign = std::max(maxAlign, GetStd430Alignment(field->getType(), a_astContext));
    return maxAlign;
  }

  return std::max<size_t>(4, a_astContext.getTypeSizeInChars(qt).getQuantity()); // scalars
}

struct ShaderLayout
{
  size_t size  = 0;
  size_t align = 1;
  bool   known = true;  ///<! false if we can't say how the type is laid out in shaders
  bool   same  = true;  ///<! size and offsets of all fields are the same as in C++
};

enum class LayoutMode { STD430, SCALAR, SCALAR_PADDED }; ///<! SCALAR_PADDED: scalar block layout of struct copies with padding fields (see GetStructPadding)

static inline size_t RoundUp(size_t a_size, size_t a_align) { return ((a_size + a_align - 1)/a_align)*a_align; }

static const kslicer::umap<std::string, int>& ShaderVectors()
{
  static const kslicer::umap<std::string, int> vectors = { {"float2", 2}, {"float3", 3}, {"float4", 4}, {"int2",  2}, {"int3",  3}, {"int4",  4},
                                                           {"uint2",  2}, {"uint3",  3}, {"uint4",  4}, {"vec2",  2}, {"vec3",  3}, {"vec4",  4},
                                                           {"ivec2",  2}, {"ivec3",  3}, {"ivec4",  4}, {"uvec2", 2}, {"uvec3", 3}, {"uvec4", 4} };
  return vectors;
}

static const kslicer::umap<std::string, int>& ShaderMatrices()
{
  static const kslicer::umap<std::string, int> matrices = { {"float2x2", 2}, {"float3x3", 3}, {"float4x4", 4}, {"mat2", 2}, {"mat3", 3}, {"mat4", 4} };
  return matrices;
}

/**
\brief layout of a type inside of a storage buffer in shaders: std430, scalar block layout, or scalar block layout of struct copies with
       padding fields; it is compared with the layout of the same type in C++. With a_pads != nullptr padding fields of the struct a_qt
       itself (not of nested ones) are written there in LayoutMode::SCALAR_PADDED.
*/
static ShaderLayout GetShaderLayout(clang::QualType a_qt, const clang::ASTContext& a_astContext, LayoutMode a_mode, std::vector<kslicer::StructPad>* a_pads = nullptr)
{
  ShaderLayout res;
  const clang::QualType qt   = a_qt.getCanonicalType();
  const size_t   hostSize    = a_astContext.getTypeSizeInChars(qt).getQuantity();
  const std::string typeName = kslicer::CleanTypeName(qt.getAsString());
  const bool     scalar      = (a_mode != LayoutMode::STD430);

  // vectors and matrices
  //
  auto pVec = ShaderVectors().find(typeName);
  auto pMat = ShaderMatrices().find(typeName);
  if(pVec != ShaderVectors().end())
  {
    const size_t n = size_t(pVec->second);
    res.size  = 4*n;
    res.align = scalar ? 4 : ((n == 2) ? 8 : 16);
  }
  else if(pMat != ShaderMatrices().end()) // columns are vectors: std430 aligns them, scalar layout does not
  {
    const size_t n = size_t(pMat->second);
    res.align = scalar ? 4 : ((n == 2) ? 8 : 16);
    res.size  = n*(scalar ? 4*n : RoundUp(4*n, res.align));
  }
  else if(auto arrayType = clang::dyn_cast<clang::ConstantArrayType>(qt.getTypePtr()))
  {
    const clang::QualType elemType = arrayType->getElementType();
    const ShaderLayout    elem     = GetShaderLayout(elemType, a_astContext, a_mode);
    const size_t   hostStride      = a_astContext.getTypeSizeInChars(elemType).getQuantity();
    const size_t   stride          = scalar ? elem.size : RoundUp(elem.size, elem.align);
    res.known = elem.known;
    res.same  = elem.same && (stride == hostStride);
    res.align = elem.align;
    res.size  = stride*arrayType->getSize().getLimitedValue();
  }
  else if(qt->isEnumeralType() || (qt->isBuiltinType() && !qt->isBooleanType() && hostSize > 0)) // bool is 1 byte in C++ and 4 bytes in shaders
  {
    res.size  = hostSize;
    res.align = hostSize;
  }
  else if(auto recordDecl = qt->getAsRecordDecl())
  {
    auto cxxDecl = clang::dyn_cast<clang::CXXRecordDecl>(recordDecl);
    if(recordDecl->isUnion() || (cxxDecl != nullptr && (cxxDecl->getNumBases() != 0 || cxxDecl->isDynamicClass())))
    {
      res.known = false;
      return res;
    }
    const clang::ASTRecordLayout& hostLayout = a_astContext.getASTRecordLayout(recordDecl);
    size_t offset = 0;
    for(auto field : recordDecl->fields())
    {
      if(field->isBitField())
      {
        res.known = false;
        return res;
      }
      const ShaderLayout fieldLayout = GetShaderLayout(field->getType(), a_astContext, a_mode);
      const size_t       hostOffset  = hostLayout.getFieldOffset(field->getFieldIndex())/8;
      offset = RoundUp(offset, fieldLayout.align);
      if(a_mode == LayoutMode::SCALAR_PADDED && hostOffset > offset && (hostOffset - offset) % 4 == 0) // padding field before 'field'
      {
        if(a_pads != nullptr)
          a_pads->push_back({field, hostOffset - offset});
        offset = hostOffset;
      }
      res.known = res.known && fieldLayout.known;
      res.same  = res.same  && fieldLayout.same && (offset == hostOffset);
      res.align = std::max(res.align, fieldLayout.align);
      offset   += fieldLayout.size;
    }
    res.size = RoundUp(offset, res.align);
    if(a_mode == LayoutMode::SCALAR_PADDED && hostSize > res.size && (hostSize - res.size) % 4 == 0 && hostSize % res.align == 0) // padding at the end
    {
      if(a_pads != nullptr)
        a_pads->push_back({nullptr, hostSize - res.size});
      res.size = hostSize;
    }
  }
  else
  {
    res.known = false;
    return res;
  }

  res.same = res.same && (res.size == hostSize);
  return res;
}

std::vector<kslicer::StructPad> kslicer::GetStructPadding(const clang::RecordDecl* a_record, const clang::ASTContext& a_astContext)
{
  std::vector<kslicer::StructPad> pads;
  if(a_record == nullptr || a_record->getDefinition() == nullptr || a_record->isDependentType() || a_record->isInvalidDecl())
    return pads;
  const clang::QualType qt = kslicer::GetRecordType(a_astContext, a_record->getDefinition());
  if(ShaderVectors().count(kslicer::CleanTypeName(qt.getCanonicalType().getAsString())) != 0 ||
     ShaderMatrices().count(kslicer::CleanTypeName(qt.getCanonicalType().getAsString())) != 0)
    return pads;
  const ShaderLayout padded = GetShaderLayout(qt, a_astContext, LayoutMode::SCALAR_PADDED, &pads);
  if(!padded.known || !padded.same)
    pads.clear(); // the host layout can't be repeated in shaders
  return pads;
}

/// true if 'a_qt' is or contains (as a field or an array element, at any depth) a struct with padding fields in shaders
static bool HasPaddedStruct(clang::QualType a_qt, const clang::ASTContext& a_astContext)
{
  const clang::QualType qt = a_qt.getCanonicalType();
  if(auto arrayType = clang::dyn_cast<clang::ConstantArrayType>(qt.getTypePtr()))
    return HasPaddedStruct(arrayType->getElementType(), a_astContext);
  auto recordDecl = qt->getAsRecordDecl();
  if(recordDecl == nullptr || recordDecl->getDefinition() == nullptr || recordDecl->isUnion())
    return false;
  const std::string typeName = kslicer::CleanTypeName(qt.getAsString());
  if(ShaderVectors().count(typeName) != 0 || ShaderMatrices().count(typeName) != 0)
    return false;
  if(!kslicer::GetStructPadding(recordDecl, a_astContext).empty())
    return true;
  for(auto field : recordDecl->getDefinition()->fields())
    if(HasPaddedStruct(field->getType(), a_astContext))
      return true;
  return false;
}

bool kslicer::NeedScalarLayout(clang::QualType a_qt, const clang::ASTContext& a_astContext)
{
  const clang::QualType qt = a_qt.getNonReferenceType().getCanonicalType();
  if(qt.isNull() || qt->isIncompleteType() || qt->isDependentType())
    return false;
  const size_t       hostStride = a_astContext.getTypeSizeInChars(qt).getQuantity();
  const ShaderLayout std430     = GetShaderLayout(qt, a_astContext, LayoutMode::STD430);
  const ShaderLayout scalar     = GetShaderLayout(qt, a_astContext, LayoutMode::SCALAR);
  const bool std430IsSame = std430.same && (RoundUp(std430.size, std430.align) == hostStride); // array stride in buffer
  const bool scalarIsSame = scalar.same && (scalar.size == hostStride);
  if(std430.known && scalar.known && !std430IsSame && scalarIsSame)
    return true;

  // structs with padding fields repeat the host layout only in scalar layout (for example with 'CUDA_MATH': 'float2' is 8 bytes aligned, 'float3' is 4)
  const ShaderLayout padded = GetShaderLayout(qt, a_astContext, LayoutMode::SCALAR_PADDED);
  return padded.known && padded.same && (padded.size == hostStride) && HasPaddedStruct(qt, a_astContext);
}

bool kslicer::InsertStructPadding(clang::Rewriter& a_rewriter, const clang::RecordDecl* a_record, const clang::ASTContext& a_astContext)
{
  const auto pads = GetStructPadding(a_record, a_astContext);
  if(pads.empty())
    return true;
  const clang::RecordDecl* pDef = a_record->getDefinition();

  int counter = 0;
  for(const auto& pad : pads)
  {
    std::stringstream text;
    if(pad.before == nullptr)
      text << "  ";
    text << "uint kslicerPad" << counter++;
    if(pad.bytes > 4)
      text << "[" << pad.bytes/4 << "]";
    text << ((pad.before == nullptr) ? ";\n" : "; "); // before the closing brace or on the line of the next field

    clang::SourceLocation loc = (pad.before != nullptr) ? pad.before->getBeginLoc() : pDef->getBraceRange().getEnd();
    if(pad.before != nullptr) // 'float a, b;': padding can't be put between declarators of one declaration
    {
      for(auto field : pDef->fields())
      {
        if(field == pad.before)
          break;
        if(field->getBeginLoc() == loc)
          return false;
      }
    }
    if(loc.isInvalid() || loc.isMacroID() || a_rewriter.InsertTextBefore(loc, text.str()))
      return false;
  }
  return true;
}

std::string kslicer::GetStructTextWithPadding(const clang::RecordDecl* a_record, const clang::SourceRange a_range, const clang::CompilerInstance& a_compiler,
                                              const std::string& a_shaderCC)
{
  if(a_record == nullptr || GetStructPadding(a_record, a_compiler.getASTContext()).empty())
    return kslicer::GetRangeSourceCode(a_range, a_compiler);
  clang::Rewriter rewriter;
  rewriter.setSourceMgr(a_compiler.getSourceManager(), a_compiler.getLangOpts());
  if(!InsertStructPadding(rewriter, a_record, a_compiler.getASTContext()))
  {
    std::cout << "  [" << a_shaderCC << "]: WARNING! padding fields can't be inserted into struct '" << a_record->getNameAsString()
              << "' (several fields in one declaration?): its layout in shaders differs from C++" << std::endl;
    return kslicer::GetRangeSourceCode(a_range, a_compiler);
  }
  return kslicer::GetRewrittenText(rewriter, a_range);
}

std::string kslicer::PaddingZeroValue(size_t a_bytes, bool a_constructorSyntax)
{
  if(a_bytes <= 4)
    return "0u";
  std::stringstream text;
  text << (a_constructorSyntax ? "uint[" + std::to_string(a_bytes/4) + "](" : std::string("{"));
  for(size_t i = 0; i < a_bytes/4; i++)
    text << ((i == 0) ? "" : ", ") << "0u";
  text << (a_constructorSyntax ? ")" : "}");
  return text.str();
}

std::string kslicer::RewriteInitListWithPadding(const clang::InitListExpr* a_list, const clang::ASTContext& a_astContext,
                                                const std::function<std::string(const clang::Stmt*)>& a_rewrite)
{
  const clang::InitListExpr* pSyntactic = a_list->isSyntacticForm() ? a_list : a_list->getSyntacticForm();
  if(pSyntactic == nullptr)
    pSyntactic = a_list;
  const auto* pRecord = a_list->getType().getCanonicalType()->getAsRecordDecl();
  if(pRecord == nullptr || pRecord->getDefinition() == nullptr)
    return "";
  const auto pads = GetStructPadding(pRecord, a_astContext);
  if(pads.empty())
    return "";

  // only positional initialization of fields: no designators and no brace elision ('{1, 2, 3}' for '{float2 a; float b;}')
  std::vector<const clang::FieldDecl*> fields;
  for(const auto* pField : pRecord->getDefinition()->fields())
    fields.push_back(pField);
  if(pSyntactic->getNumInits() > fields.size())
    return "";
  for(unsigned i = 0; i < pSyntactic->getNumInits(); i++)
  {
    const clang::Expr* pInit = pSyntactic->getInit(i);
    if(llvm::isa<clang::DesignatedInitExpr>(pInit))
      return "";
    const clang::QualType fieldType = fields[i]->getType().getCanonicalType().getUnqualifiedType();
    const clang::QualType initType  = pInit->IgnoreImplicit()->getType().getCanonicalType().getUnqualifiedType();
    if((fieldType->isRecordType() || fieldType->isArrayType()) && !llvm::isa<clang::InitListExpr>(pInit->IgnoreImplicit()) && fieldType != initType)
      return "";
  }

  std::string text = "{";
  bool first = true;
  auto append = [&](const std::string& a_value) { text += (first ? "" : ", ") + a_value; first = false; };
  for(unsigned i = 0; i < pSyntactic->getNumInits(); i++)
  {
    for(const auto& pad : pads)
      if(pad.before == fields[i])
        append(PaddingZeroValue(pad.bytes, false));
    append(a_rewrite(pSyntactic->getInit(i)));
  }
  if(pSyntactic->getNumInits() == fields.size()) // all fields are written ('{}' and partial lists give default values to the rest)
    for(const auto& pad : pads)
      if(pad.before == nullptr)
        append(PaddingZeroValue(pad.bytes, false));
  return text + "}";
}

void kslicer::MainClassInfo::ProcessHashMaps(const clang::ASTContext& a_astContext)
{
  hashMaps.clear();
  for(const auto& member : dataMembers)
  {
    if(!member.isContainer || !IsHashMapContainer(member.containerType))
      continue;

    HashMapInfo info;
    info.name       = member.name;
    info.valueType  = kslicer::CleanTypeName(member.containerDataType);
    info.slotType   = HashMapSlotTypeName(member.name);
    info.valueSize  = member.containerDataSize;
    info.valueAlign = std::max<size_t>(4, member.containerDataAlign);

    if(member.containerKeyType == "int")
    {
      info.keyType  = "int";
      info.sentinel = "int(0x80000000)";
    }
    else if(member.containerKeyType == "unsigned int")
    {
      info.keyType  = "uint";
      info.sentinel = "0xFFFFFFFFu";
    }
    else
    {
      std::cout << "  [kslicer]: error, std::unordered_map '" << member.name.c_str() << "' has key of type '" << member.containerKeyType.c_str()
                << "'; only 32 bit 'int' and 'uint' keys are supported" << std::endl;
      continue;
    }

    if(info.valueSize == 0 || info.valueSize % 4 != 0)
    {
      std::cout << "  [kslicer]: error, std::unordered_map '" << member.name.c_str() << "' has value of type '" << info.valueType.c_str()
                << "' with size " << info.valueSize << "; size of value must be multiple of 4 bytes" << std::endl;
      continue;
    }

    static const auto predefined = ListPredefinedAligmentTypes(); // float3 is fine: std430 places 'key' right after it
    const bool isUserStruct = (member.pContainerDataTypeDeclIfRecord != nullptr) && (predefined.find(info.valueType) == predefined.end());
    if(isUserStruct && info.valueSize % info.valueAlign != 0) // std430 rounds struct size up to its aligment, C++ may not
    {
      std::cout << "  [kslicer]: error, std::unordered_map '" << member.name.c_str() << "' has value of type '" << info.valueType.c_str()
                << "' with size " << info.valueSize << ", which is not multiple of its aligment in shaders (" << info.valueAlign
                << "); please add padding fields to '" << info.valueType.c_str() << "'" << std::endl;
      continue;
    }

    const size_t rawSize = info.valueSize + sizeof(uint32_t); // {X val; Key key;}
    info.slotSize = ((rawSize + info.valueAlign - 1) / info.valueAlign) * info.valueAlign;
    info.padWords = (info.slotSize - rawSize) / sizeof(uint32_t);

    hashMaps[member.name] = info;
    std::cout << "  hash map " << info.name.c_str() << ": std::unordered_map<" << info.keyType.c_str() << "," << info.valueType.c_str() << ">, slot size = "
              << info.slotSize << " bytes (" << info.padWords << " padding words)" << std::endl;
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////// Slang rewriting ///////////////////////////////////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::SlangRewriter::RewriteHashMapSubscript(clang::CXXOperatorCallExpr* expr)
{
  if(!WasNotRewrittenYet(expr) || GetHashMapSubscript(expr) != expr)
    return false;

  const std::string mapName = GetHashMapNameFromExpr(expr->getArg(0));
  const std::string keyText = RecursiveRewrite(expr->getArg(1));
  ReplaceText(expr->getSourceRange(), mapName + "[" + HashMapFuncName(mapName, "insert") + "(" + keyText + ")].val");
  MarkRewritten(expr);
  return true;
}

bool kslicer::SlangRewriter::RewriteHashMapMemberCall(clang::CXXMemberCallExpr* call)
{
  if(!WasNotRewrittenYet(call) || !IsHashMapType(call->getObjectType()))
    return false;

  const std::string mapName = GetHashMapNameFromExpr(call->getImplicitObjectArgument());
  const std::string fname   = call->getMethodDecl()->getNameAsString();
  if(mapName == "")
  {
    kslicer::PrintError("std::unordered_map is supported in GPU code only as a member of main class", call->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }

  const std::string capacity = m_codeInfo->pShaderCC->UBOAccess(mapName + "_capacity");
  const std::string size     = m_codeInfo->pShaderCC->UBOAccess(mapName + "_size");
  const std::string argText  = (call->getNumArgs() > 0) ? RecursiveRewrite(call->getArg(0)) : "";
  const std::string findText = HashMapFuncName(mapName, "find") + "(" + argText + ")";

  std::string result;
  if(fname == "find")
    result = findText;
  else if(fname == "end" || fname == "cend")
    result = capacity;
  else if(fname == "count")
    result = "(" + findText + " != " + capacity + " ? 1u : 0u)";
  else if(fname == "contains")
    result = "(" + findText + " != " + capacity + ")";
  else if(fname == "at")
    result = mapName + "[" + findText + "].val";
  else if(fname == "size")
    result = size;
  else if(fname == "empty")
    result = "(" + size + " == 0)";
  else
  {
    kslicer::PrintError("std::unordered_map::" + fname + " is not supported in GPU code", call->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }

  ReplaceText(call->getSourceRange(), result);
  MarkRewritten(call);
  return true;
}

bool kslicer::SlangRewriter::RewriteHashMapIteratorAccess(clang::MemberExpr* expr)
{
  if(!WasNotRewrittenYet(expr))
    return false;

  auto arrow = clang::dyn_cast<clang::CXXOperatorCallExpr>(expr->getBase()->IgnoreImpCasts());
  if(arrow == nullptr || arrow->getOperator() != clang::OO_Arrow || arrow->getNumArgs() != 1 || !IsHashMapIteratorType(arrow->getArg(0)->getType()))
    return false;

  const std::string mapName = GetHashMapNameFromExpr(arrow->getArg(0));
  const std::string member  = expr->getMemberDecl()->getNameAsString();
  if(mapName == "")
  {
    kslicer::PrintError("can't find std::unordered_map for this iterator; declare it as 'auto it = m_map.find(key)'", expr->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }
  if(member != "first" && member != "second")
    return false;

  const std::string itText = RecursiveRewrite(arrow->getArg(0));
  std::string sentinel = "";
  auto pMap = m_codeInfo->hashMaps.find(mapName);
  if(pMap != m_codeInfo->hashMaps.end())
    sentinel = pMap->second.sentinel;
  if(member == "first") // keys are stored as 'key ^ sentinel' (zero-filled slot is empty, see 'clear()')
    ReplaceText(expr->getSourceRange(), "(" + mapName + "[" + itText + "].key ^ " + sentinel + ")");
  else
    ReplaceText(expr->getSourceRange(), mapName + "[" + itText + "].val");
  MarkRewritten(expr);
  return true;
}

bool kslicer::SlangRewriter::IsHashMapExprValueUsed(const clang::Expr* a_expr)
{
  return kslicer::IsHashMapExprValueUsed(a_expr, m_compiler.getASTContext());
}

/// false if expression is a statement by itself ('m_hist[key]++;'), true if its value is used ('uint n = m_hist[key]++;')
bool kslicer::IsHashMapExprValueUsed(const clang::Expr* a_expr, clang::ASTContext& astContext)
{
  clang::DynTypedNode node = clang::DynTypedNode::create(*a_expr);
  for(int depth = 0; depth < 16; depth++)
  {
    const auto parents = astContext.getParents(node);
    if(parents.size() == 0)
      return false;
    const auto& parent = parents[0];
    if(parent.get<clang::CompoundStmt>() != nullptr)
      return false;
    if(auto forStmt = parent.get<clang::ForStmt>()) // 'for(...; ...; m[k]++)'
      return (forStmt->getInc() != node.get<clang::Expr>());
    const clang::Expr* parentExpr = parent.get<clang::Expr>();
    if(parentExpr != nullptr && (clang::isa<clang::ParenExpr>(parentExpr) || clang::isa<clang::ExprWithCleanups>(parentExpr) || clang::isa<clang::ImplicitCastExpr>(parentExpr)))
    {
      if(clang::isa<clang::ImplicitCastExpr>(parentExpr) && clang::dyn_cast<clang::ImplicitCastExpr>(parentExpr)->getCastKind() != clang::CK_ToVoid)
        return true;
      node = parent;
      continue;
    }
    if(parent.get<clang::IfStmt>() != nullptr || parent.get<clang::WhileStmt>() != nullptr) // body of 'if' without braces, or condition
    {
      if(auto ifStmt = parent.get<clang::IfStmt>())
        return ifStmt->getCond() == node.get<clang::Expr>();
      return true;
    }
    return true;
  }
  return true;
}

bool kslicer::SlangRewriter::RewriteHashMapAtomicAdd(const clang::Expr* a_wholeExpr, const clang::Expr* a_lhs, const std::string& a_value)
{
  if(!WasNotRewrittenYet(a_wholeExpr))
    return false;

  const std::string typeName = a_lhs->getType().getNonReferenceType().getCanonicalType().getUnqualifiedType().getAsString();
  std::string slangType;
  if(typeName == "int")
    slangType = "int";
  else if(typeName == "unsigned int")
    slangType = "uint";
  else if(typeName == "float")
    slangType = "float";
  else
  {
    kslicer::PrintError("atomic update of std::unordered_map value is supported only for 'int', 'uint' and 'float', but not for '" + typeName + "'", 
                        a_wholeExpr->getSourceRange(), m_compiler.getSourceManager());
    return false;
  }

  std::string func = "InterlockedAdd"; // hardware atomics; used when value is not emulated via 'uint' view of the slot buffer

  const clang::CXXOperatorCallExpr* subscript = GetHashMapSubscript(a_lhs);
  const std::string mapName = GetHashMapNameFromExpr(subscript->getArg(0));

  std::string path = "";            // 'm_items[key].val.x' ==> '.x'
  {
    const clang::Expr* expr = a_lhs->IgnoreParenImpCasts();
    while(auto memberExpr = clang::dyn_cast<clang::MemberExpr>(expr))
    {
      const std::string name = memberExpr->getMemberDecl()->getNameAsString();
      if(name != "")                  // skip anonymous unions and structs, 'float4::x' in LiteMath for example
        path = "." + name + path;
      expr = memberExpr->getBase()->IgnoreParenImpCasts();
    }
  }

  // value of the whole expression is used ('uint n = m_items[key].cnt++'): atomic add which returns old value, 'hmap_m_items_fetch_add_cnt(key, 1)'
  //
  if(IsHashMapExprValueUsed(a_wholeExpr))
  {
    if(slangType != "int" && slangType != "uint")
    {
      kslicer::PrintError("value of atomic update of std::unordered_map value is used, this is supported only for 'int' and 'uint', but not for '" + typeName + "'",
                          a_wholeExpr->getSourceRange(), m_compiler.getSourceManager());
      return false;
    }
    bool returnOld = false;
    if(auto unary = clang::dyn_cast<clang::UnaryOperator>(a_wholeExpr))
      returnOld = unary->isPostfix();

    MainClassInfo::HashMapAddFunc fetchFunc;
    fetchFunc.mapName    = mapName;
    fetchFunc.path       = ".val" + path;
    fetchFunc.valueType  = slangType;
    fetchFunc.atomicFunc = func;
    fetchFunc.fetch      = true;
    fetchFunc.returnOld  = returnOld;
    fetchFunc.subgroups  = m_codeInfo->hashMapSubgroups;
    fetchFunc.name       = HashMapFuncName(mapName, returnOld ? "fetch_add" : "add_fetch");
    for(char c : path)
      fetchFunc.name += (c == '.') ? '_' : c;
    m_codeInfo->hashMapAddFuncs[fetchFunc.name] = fetchFunc;

    const std::string keyText = RecursiveRewrite(subscript->getArg(1));
    ReplaceText(a_wholeExpr->getSourceRange(), fetchFunc.name + "(" + keyText + ", " + slangType + "(" + a_value + "))");
    MarkRewritten(a_wholeExpr);
    return true;
  }

  if(slangType == "float" && !m_codeInfo->atomicFloatEmul)
    m_codeInfo->globalShaderFeatures.useFloatAtomicAdd = true;

  // '-atomicf_emul 1|2': CAS on 'uint' view of the slot buffer ('m_sum_asUint'), word index = slot*slotWords + offset of the field inside 'X'
  //
  bool     viaUintAlias = (slangType == "float" && m_codeInfo->atomicFloatEmul);
  uint32_t slotWords = 0, wordOffset = 0;
  if(viaUintAlias)
  {
    uint64_t offsetInBytes = 0;
    bool     pathOk        = true;
    kslicer::GetMemberPathOffset(a_lhs, m_compiler.getASTContext(), offsetInBytes, pathOk); // 'val' has zero offset in slot
    auto pMap = m_codeInfo->hashMaps.find(mapName);
    if(pathOk && pMap != m_codeInfo->hashMaps.end() && offsetInBytes % 4 == 0)
    {
      slotWords  = uint32_t(pMap->second.slotSize/4);
      wordOffset = uint32_t(offsetInBytes/4);
      m_codeInfo->uintAliasBuffers.insert(mapName);
    }
    else
    {
      viaUintAlias = false;
      m_codeInfo->globalShaderFeatures.useFloatAtomicAdd = true;
      kslicer::PrintWarning("can't apply '-atomicf_emul' to this hash map value, hardware float atomics are used here (shaderBufferFloat32AtomicAdd is required)", a_wholeExpr->getSourceRange(), m_compiler.getSourceManager());
    }
  }

  if(m_codeInfo->hashMapSubgroups) // aggregate updates of the same key inside subgroup: 'hmap_m_hist_add(key, value)'
  {
    const std::string keyText = RecursiveRewrite(subscript->getArg(1));

    MainClassInfo::HashMapAddFunc addFunc;
    addFunc.mapName      = mapName;
    addFunc.path         = ".val" + path;
    addFunc.valueType    = slangType;
    addFunc.atomicFunc   = func;
    addFunc.viaUintAlias = viaUintAlias;
    addFunc.slotWords    = slotWords;
    addFunc.wordOffset   = wordOffset;
    addFunc.subgroups    = true;
    addFunc.name       = HashMapFuncName(mapName, "add");
    for(char c : path)
      addFunc.name += (c == '.') ? '_' : c;
    m_codeInfo->hashMapAddFuncs[addFunc.name] = addFunc;

    ReplaceText(a_wholeExpr->getSourceRange(), addFunc.name + "(" + keyText + ", " + slangType + "(" + a_value + "))");
    MarkRewritten(a_wholeExpr);
    return true;
  }

  if(viaUintAlias)
  {
    const std::string keyText   = RecursiveRewrite(subscript->getArg(1));
    const std::string wordIndex = HashMapFuncName(mapName, "insert") + "(" + keyText + ")*" + std::to_string(slotWords) + " + " + std::to_string(wordOffset);
    ReplaceText(a_wholeExpr->getSourceRange(), "InterlockedAddEmul1fU(" + mapName + "_asUint, " + wordIndex + ", float(" + a_value + "))");
    MarkRewritten(a_wholeExpr);
    return true;
  }

  const std::string lhsText = RecursiveRewrite(a_lhs);
  ReplaceText(a_wholeExpr->getSourceRange(), func + "(" + lhsText + ", " + slangType + "(" + a_value + "))");
  MarkRewritten(a_wholeExpr);
  return true;
}
