#include "initial_pass.h"
#include "graphics_pipeline.h"
#include <iostream>
#include <vector>
#include <string>

clang::TypeDecl* kslicer::SplitContainerTypes(const clang::ClassTemplateSpecializationDecl* specDecl, std::string& a_containerType, std::string& a_containerDataType)
{
  a_containerType = specDecl->getNameAsString();
  const auto& templateArgs = specDecl->getTemplateArgs();

  clang::TypeDecl* result = nullptr;
  const unsigned dataArgId = (kslicer::IsHashMapContainer(a_containerType) && templateArgs.size() > 1) ? 1 : 0; // std::unordered_map<Key,X> ==> 'X'
  if(templateArgs.size() > dataArgId && templateArgs[dataArgId].getKind() != clang::TemplateArgument::Type) // 'Foo<true>', 'Foo<4>': user class template, not a container
  {
    a_containerDataType = "unknown";
    return nullptr;
  }

  if(templateArgs.size() > 0)
  {
    clang::QualType qt  = templateArgs[dataArgId].getAsType();
    a_containerDataType = qt.getAsString();
    auto pRecordType = qt->getAsStructureType();
    if(pRecordType != nullptr)
      result = pRecordType->getDecl();
  }
  else
    a_containerDataType = "unknown";

  return result;
}


kslicer::KernelInfo::ArgInfo kslicer::ProcessParameter(const clang::ParmVarDecl *p)
{
  clang::QualType q = p->getType();

  kslicer::KernelInfo::ArgInfo arg;
  arg.name = p->getNameAsString();
  arg.type = clang::QualType::getAsString(q.split(), clang::PrintingPolicy{ {} });
  arg.kind = kslicer::GetKindOfType(q);
  arg.size = 1;
  if (q->isPointerType())
  {
    arg.size = 1; // Because C always pass reference
    arg.kind = kslicer::DATA_KIND::KIND_POINTER;
    arg.scalarLayout = kslicer::NeedScalarLayout(q->getPointeeType(), p->getASTContext());
  }
  else if(q->isReferenceType())
  {
    arg.isReference = true;
    auto dataType = q.getNonReferenceType();
    auto typeDecl = dataType->getAsRecordDecl();

    if(typeDecl != nullptr && clang::isa<clang::ClassTemplateSpecializationDecl>(typeDecl))
    {
      arg.isContainer = true;
      auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
      kslicer::SplitContainerTypes(specDecl, arg.containerType, arg.containerDataType);
      arg.kind = kslicer::GetContainerTypeDataKind(arg.containerType);
    }
  }

  return arg;
}

bool kslicer::InitialPassRecursiveASTVisitor::ProcessKernelDef(const CXXMethodDecl *f, kslicer::umap<std::string, KernelInfo>& a_funcList, const std::string& a_className)
{
  if (!f || !f->hasBody())
    return false;

  const QualType retType  = f->getReturnType();
  std::string retTypeName = retType.getAsString();

  DeclarationNameInfo dni = f->getNameInfo();
  DeclarationName dn      = dni.getName();

  KernelInfo info;
  info.name        = dn.getAsString();
  info.className   = a_className;
  info.astNode     = f;
  info.return_type = retType.getAsString();
  info.isBoolTyped = retType.isTrivialType(m_astContext) && (retTypeName == "bool" || retTypeName == "_Bool");

  if(retType->isPointerType())
  {
    auto qtOfClass    = retType->getPointeeType();
    info.return_class = qtOfClass.getAsString();
  }

  for (unsigned int i = 0; i < f->getNumParams(); ++i) 
  {
    auto parameter = f->parameters()[i];
    auto argInfo   = kslicer::ProcessParameter(parameter);
    argInfo.sizeOf = m_astContext.getTypeSize(parameter->getType()) / 8;
    info.args.push_back(argInfo);
  }

  info.debugOriginalText = kslicer::GetRangeSourceCode(f->getSourceRange(), m_compiler);

  if(a_className == MAIN_CLASS_NAME)
    a_funcList[info.name] = info;
  else if(m_baseClassInfo.find(a_className) != m_baseClassInfo.end())
  {
    auto pOldFunc = a_funcList.find(info.name);
    if(pOldFunc == a_funcList.end())
      a_funcList[info.name] = info;
    else
    {
      auto pCurr = m_baseClassInfo.find(a_className);
      auto pOld  = m_baseClassInfo.find(pOldFunc->second.className);
      if(pOld != m_baseClassInfo.end() && pCurr != m_baseClassInfo.end())
      {
        if(pCurr->second.baseClassOrder > pOld->second.baseClassOrder)
          a_funcList[info.name] = info;
        else
          return false;
      }
      else
        return false;
    }
  }
  else
    a_funcList[a_className + "::" + info.name] = info;

  return true;
}


bool kslicer::InitialPassRecursiveASTVisitor::VisitCXXRecordDecl(CXXRecordDecl* record)
{
  if(!record->hasDefinition())
    return true;

  const auto pType = kslicer::GetTypeForDecl(record);
  if(pType == nullptr)
    return true;

  const QualType qt   = pType->getLocallyUnqualifiedSingleStepDesugaredType();
  const auto typeName = ClearTypeName(qt.getAsString());

  auto pCompos = m_composedClassInfo.find(typeName);
  auto pBase   = m_baseClassInfo.find(typeName);

  //std::cout << "  [VisitCXXRecordDecl]: " << typeName.c_str() << std::endl;

  if(typeName == MAIN_CLASS_NAME)
    mci.astNode = record;
  else if(pBase != m_baseClassInfo.end())
    pBase->second.astNode = record;
  else if(pCompos != m_composedClassInfo.end())
  {
    pCompos->second.astNode = record;
    if(typeName == m_composImplName && m_composImplBases.empty())
      RegisterComposedBases(record);
  }
  else if(!record->isPOD())
    m_classList.push_back(record); // rememer for futher processing of complex classes

  return true;
}

// Inheritance in composed classes: the base classes of the implementation of a composed interface (up to the
// interface or any other already registered composed class) are registered as composed classes too, so that
// their data members and member functions are merged into the implementation later (see PerformInheritanceMerge
// in kslicer_main.cpp). Base classes are usually parsed before the derived class, so their already visited
// fields and methods are processed here; methods defined out of class later are visited as usual.
//
void kslicer::InitialPassRecursiveASTVisitor::RegisterComposedBases(const CXXRecordDecl* a_record)
{
  std::vector<const CXXRecordDecl*> queue = {a_record};
  for(size_t i = 0; i < queue.size(); i++)
  {
    for(const auto& base : queue[i]->bases())
    {
      const CXXRecordDecl* baseDecl = base.getType()->getAsCXXRecordDecl();
      if(baseDecl == nullptr || !baseDecl->hasDefinition())
        continue;
      baseDecl = baseDecl->getDefinition();
      const auto pType = kslicer::GetTypeForDecl(baseDecl);
      if(pType == nullptr)
        continue;
      const std::string baseName = ClearTypeName(pType->getLocallyUnqualifiedSingleStepDesugaredType().getAsString());
      if(m_composedClassInfo.find(baseName) != m_composedClassInfo.end()) // the interface (or already registered): stop here
        continue;

      m_composedClassInfo[baseName] = ClassInfo(baseName);
      m_composedClassInfo[baseName].astNode = baseDecl;
      m_composImplBases.push_back(baseName);
      std::cout << "  found base class of composed implementation: " << baseName.c_str() << std::endl;

      for(FieldDecl* fd : baseDecl->fields())
        VisitFieldDecl(fd);
      for(CXXMethodDecl* method : baseDecl->methods())
      {
        const FunctionDecl* def = method->getDefinition();
        CXXMethodDecl* use = (def != nullptr) ? const_cast<CXXMethodDecl*>(clang::cast<CXXMethodDecl>(def)) : method;
        VisitCXXMethodDecl(use);
      }
      queue.push_back(baseDecl);
    }
  }
}

static kslicer::uset<std::string> ListExcludedTypes()
{
  kslicer::uset<std::string> res = kslicer::ListPredefinedMathTypes();
  res.insert("float3x3");
  res.insert("RowTmp");
  res.insert("uchar4");
  res.insert("ushort4");
  res.insert("uchar");
  res.insert("fstream");
  res.insert("in");
  res.insert("ushort2");
  res.insert("binary");
  res.insert("istream");
  res.insert("FILE");
  res.insert("Box4f");
  res.insert("other");
  res.insert("ptrdiff_t");
  res.insert("size_t");
  res.insert("aligned");
  res.insert("uint");
  res.insert("allocator");
  res.insert("ostream");
  res.insert("int64_t");
  res.insert("uint16_t");
  res.insert("const_iterator");
  res.insert("placeholder");
  res.insert("int16_t");
  res.insert("ushort");
  res.insert("value_type");
  res.insert("uint8_t");
  res.insert("uint64_t");
  res.insert("pod_traits");
  res.insert("int8_t");
  res.insert("ofstream");
  res.insert("remove_reference");
  res.insert("coutT");
  res.insert("type");
  res.insert("int32_t");
  res.insert("buffer");
  res.insert("pointer");
  res.insert("initializer_list");
  res.insert("reference");
  res.insert("const_reference");
  res.insert("numeric_limits");
  res.insert("size_type");
  res.insert("rebind");
  res.insert("Ray4f");
  res.insert("iterator");
  res.insert("vector");
  res.insert("const_pointer");
  res.insert("uint32_t");
  res.insert("difference_type");
  res.insert("");
  return res;
}

bool kslicer::InitialPassRecursiveASTVisitor::VisitTypeDecl(TypeDecl* type)
{
  static const auto excludedTypes = ListExcludedTypes();

  const auto Entry = m_sourceManager.getFileEntryRefForID(m_sourceManager.getFileID(type->getLocation()));
  if(!Entry)
    return true;

  std::string FileName  = Entry->getName().str();
  const bool isDefinitelyInsideShaders = m_codeInfo.NeedToProcessDeclInFile(FileName);

  if(clang::isa<clang::CXXRecordDecl>(type))
  {
    // currently we don't put polimorphic C++ classes to shaders, in far future we need to process them in special way probably
    //
    clang::CXXRecordDecl* pCXXDecl = clang::dyn_cast<clang::CXXRecordDecl>(type);

    //std::string typeName = pCXXDecl->getNameAsString();
    //auto pAstNode = m_codeInfo.allASTNodes.find(typeName);
    //if(pAstNode == m_codeInfo.allASTNodes.end())
    //  m_codeInfo.allASTNodes[typeName] = pCXXDecl;

    if(!pCXXDecl->hasDefinition())
      return true;
    if(pCXXDecl->isPolymorphic() || pCXXDecl->isAbstract())
      return true;
  }

  kslicer::DeclInClass decl;

  if(clang::isa<clang::RecordDecl>(type))
  {
    clang::RecordDecl* pRecord = clang::dyn_cast<clang::RecordDecl>(type);
    decl.name      = pRecord->getNameAsString();
    decl.type      = pRecord->getNameAsString();
    decl.srcRange  = pRecord->getSourceRange ();
    decl.srcHash   = kslicer::GetHashOfSourceRange(decl.srcRange);
    decl.order     = m_currId;
    decl.kind      = kslicer::DECL_IN_CLASS::DECL_STRUCT;
    decl.extracted = true;
    decl.astNode   = type;
    
    //if(decl.name == "GBuffElem" || decl.name == "PackedVertex")
    //{
    //  int a = 2;
    //}

    if(decl.name != m_codeInfo.mainClassName &&
       decl.name != std::string("class ") + m_codeInfo.mainClassName &&
       decl.name != std::string("struct ") + m_codeInfo.mainClassName)
    {
      if(isDefinitelyInsideShaders)
        m_transferredDecl[decl.name] = decl;
      else if(excludedTypes.find(decl.name) == excludedTypes.end())
        m_storedDecl     [decl.name] = decl;
      m_currId++;
    }
  }
  else if(isa<TypedefNameDecl>(type)) // both 'typedef A B;' and 'using B = A;'
  {
    TypedefNameDecl* pTargetTpdf = dyn_cast<TypedefNameDecl>(type);
    const auto qt  = pTargetTpdf->getUnderlyingType();
    decl.name      = pTargetTpdf->getNameAsString();
    decl.type      = qt.getAsString();
    decl.srcRange  = pTargetTpdf->getSourceRange();
    decl.srcHash   = kslicer::GetHashOfSourceRange(decl.srcRange);
    decl.order     = m_currId;
    decl.kind      = kslicer::DECL_IN_CLASS::DECL_TYPEDEF;
    decl.extracted = true;
    decl.astNode   = type;
    if(isDefinitelyInsideShaders)
      m_transferredDecl[decl.name] = decl;
    else if(excludedTypes.find(decl.name) == excludedTypes.end())
      m_storedDecl     [decl.name] = decl;
    m_currId++;
  }
  else if(isa<EnumDecl>(type))
  {
    EnumDecl* pEnumDecl = dyn_cast<EnumDecl>(type);

    for(auto it = pEnumDecl->enumerator_begin(); it != pEnumDecl->enumerator_end(); ++it)
    {
      EnumConstantDecl* pConstntDecl = (*it);
      decl.name      = pConstntDecl->getNameAsString();
      decl.type      = "const uint";
      if(pConstntDecl->getInitExpr() != nullptr)
        decl.srcRange  = pConstntDecl->getInitExpr()->getSourceRange();
      decl.srcHash   = kslicer::GetHashOfSourceRange(decl.srcRange);
      decl.order     = m_currId;
      decl.kind      = kslicer::DECL_IN_CLASS::DECL_CONSTANT;
      decl.extracted = true;
      decl.astNode   = type;
      if(isDefinitelyInsideShaders)
        m_transferredDecl[decl.name] = decl;
      else if(excludedTypes.find(decl.name) == excludedTypes.end())
        m_storedDecl     [decl.name] = decl;
      m_currId++;
    }

  }

  //std::string text = GetRangeSourceCode(type->getSourceRange(), m_compiler);
  return true;
}

bool kslicer::InitialPassRecursiveASTVisitor::VisitVarDecl(VarDecl* pTargetVar)
{
  const auto Entry = m_sourceManager.getFileEntryRefForID(m_sourceManager.getFileID(pTargetVar->getLocation()));
  if(!Entry)
    return true;

  std::string FileName = Entry->getName().str();
  if(!m_codeInfo.NeedToProcessDeclInFile(FileName))
    return true;

  const clang::QualType qt  = pTargetVar->getType();
  const std::string varType = qt.getAsString();
  if(varType == "complex" || varType == "LiteMath::complex")
    m_codeInfo.useComplexNumbers = true;

  kslicer::DeclInClass decl;
  if(pTargetVar->isConstexpr())
  {
    decl.name      = pTargetVar->getNameAsString();
    decl.type      = qt.getAsString();
    decl.varNode   = pTargetVar;
    auto posOfDD = decl.type.find("::");
    if(posOfDD != std::string::npos)
      decl.type = decl.type.substr(posOfDD+2);

    decl.srcRange  = pTargetVar->getInit()->getSourceRange();
    decl.srcHash   = kslicer::GetHashOfSourceRange(decl.srcRange);
    decl.order     = m_currId;
    decl.kind      = kslicer::DECL_IN_CLASS::DECL_CONSTANT;
    decl.extracted = true;

    if(kslicer::GetRangeSourceCode(decl.srcRange, m_compiler) == "")
    {
      std::string text = kslicer::GetRangeSourceCode(pTargetVar->getSourceRange(), m_compiler);
      const auto pos = text.find_last_of("=");
      if(pos != std::string::npos)
        decl.lostValue = text.substr(pos + 1, text.size());
    }

    if(qt->isConstantArrayType())
    {
      auto arrayType = dyn_cast<ConstantArrayType>(qt.getTypePtr());
      assert(arrayType != nullptr);
      QualType qtOfElem = arrayType->getElementType();
      decl.isArray   = true;
      decl.arraySize = arrayType->getSize().getLimitedValue();
      decl.type      = qtOfElem.getAsString();
      //auto typeInfo2 = m_astContext.getTypeInfo(qtOfElem);
      //varInfo.sizeInBytesOfArrayElement = typeInfo2.Width / 8;
    }

    m_transferredDecl[decl.name] = decl;
    m_currId++;
  }

  return true;
}

std::vector<kslicer::DeclInClass> kslicer::InitialPassRecursiveASTVisitor::GetExtractedDecls()
{
  std::vector<kslicer::DeclInClass> generalDecls;
  generalDecls.reserve(m_transferredDecl.size());
  for(const auto decl : m_transferredDecl)
    generalDecls.push_back(decl.second);
  std::sort(generalDecls.begin(), generalDecls.end(), [](const auto& a, const auto& b) { return a.order < b.order; } );
  return generalDecls;
}

kslicer::CPP11_ATTR kslicer::GetMethodAttr(const clang::CXXMethodDecl* f, clang::CompilerInstance& a_compiler)
{
  if(!f->hasAttrs())
    return CPP11_ATTR::ATTR_UNKNOWN;

  auto attrs = f->getAttrs();
  for(const auto& attr : attrs)
  {
    const std::string text = kslicer::GetRangeSourceCode(attr->getRange(), a_compiler);
    if(text == "kslicer::setter")
      return CPP11_ATTR::ATTR_SETTER;
    if(text == "kslicer::kernel" || text == "kslicer::kernel1D" || text == "kslicer::kernel2D" || text == "kslicer::kernel3D")
      return CPP11_ATTR::ATTR_KERNEL;
  }
  return CPP11_ATTR::ATTR_UNKNOWN;
}

std::string kslicer::ClearTypeName(const std::string& a_typeName)
{
  std::string copystr = a_typeName;
  ReplaceFirst(copystr, "const struct ", "");
  ReplaceFirst(copystr, "const class ", "");
  ReplaceFirst(copystr, "struct ", "");
  ReplaceFirst(copystr, "class ", "");
  return copystr;
}

bool kslicer::InitialPassRecursiveASTVisitor::VisitCXXMethodDecl(CXXMethodDecl* f)
{
  if(f->isStatic())
    return true;

  // Get name of function
  const DeclarationNameInfo dni = f->getNameInfo();
  const DeclarationName dn      = dni.getName();
  const std::string fname       = dn.getAsString();
  const std::string fsrcfull    = kslicer::GetRangeSourceCode(f->getSourceRange(), m_compiler);
  const std::string fdecl       = fsrcfull.substr(0, fsrcfull.find(")")+1);

  const QualType qThisType = f->getThisType();
  const QualType classType = qThisType.getTypePtr()->getPointeeType();
  std::string thisTypeName = ClearTypeName(classType.getAsString());

  auto pAstNode = m_codeInfo.allASTNodes.find(thisTypeName);
  if(pAstNode == m_codeInfo.allASTNodes.end())
    m_codeInfo.allASTNodes[thisTypeName] = f->getParent();

  const bool isMainClassMember = (thisTypeName == MAIN_CLASS_NAME);
  const auto pCompos           = m_composedClassInfo.find(thisTypeName);
  const auto pBase             = m_baseClassInfo.find(thisTypeName);

  if(isMainClassMember && this->MAIN_FILE_INCLUDE == "") // check only actual main class
  {
    auto funcSourceRange    = f->getSourceRange();
    auto fileName           = m_sourceManager.getFilename(funcSourceRange.getBegin());
    this->MAIN_FILE_INCLUDE = fileName;
  }

  if(isMainClassMember && fsrcfull != fdecl) // we need to store MethodDec with full source code, not hust decls just save this for further process in templated text rendering_host.cpp
    mci.funMembers[fname] = f;
  else if (isMainClassMember && fsrcfull == fdecl && fdecl.find("Block(") != std::string::npos) // needed for override CPU imple of XXXBlock functions
    mci.funMembers[fname] = f;
  else if (pBase != m_baseClassInfo.end())
    pBase->second.funMembers[fname] = f;
  else if (pCompos != m_composedClassInfo.end())
    pCompos->second.funMembers[fname] = f;

  if (f->hasBody())
  {
    auto attr = kslicer::GetMethodAttr(f, m_compiler);

    if(m_codeInfo.IsKernel(fname)) //
    {
      if(isMainClassMember)
      {
        if(ProcessKernelDef(f, mci.funKernels, thisTypeName)) // thisTypeName::f ==> functions
        {
          std::cout << "  found member kernel " << thisTypeName.c_str() << "::" << fname.c_str() << std::endl;
          if(mci.ctors.size() == 0)
          {
            clang::CXXRecordDecl* pClasDecl =	f->getParent();
            for(auto ctor : pClasDecl->ctors())
            {
              if(!ctor->isCopyOrMoveConstructor())
                mci.ctors.push_back(ctor);
            }
          }
        }
      }
      else if(pBase != m_baseClassInfo.end())
      {
        if(ProcessKernelDef(f, pBase->second.funKernels, pBase->first))
          std::cout << "  found member function " << pBase->first.c_str() << "::" << fname.c_str() << std::endl;
      }
      else if(pCompos != m_composedClassInfo.end())
      {
        if(ProcessKernelDef(f, pCompos->second.funKernels, pCompos->first))
          std::cout << "  found member function " << pCompos->first.c_str() << "::" << fname.c_str() << std::endl;
      }
      else // extract other kernels and classes
      {
        //if(ProcessKernelDef(f, mci.otherFunctions, thisTypeName)) // thisTypeName::f ==> otherFunctions
        //  std::cout << "  found other kernel " << thisTypeName.c_str() << "::" << fname.c_str() << std::endl;
      }
    }
    else if(m_mainFuncts.find(fname) != m_mainFuncts.end())
    {
      std::cout << std::endl << "  control function has found: "; 
      const clang::CXXRecordDecl* parentClass = f->getParent();
      if(parentClass != nullptr)
      {
        const clang::IdentifierInfo* classInfo = parentClass->getIdentifier();
        std::string classNameVal = classInfo->getName().str();
        std::cout << classNameVal.c_str() << "::" << fname.c_str() << std::endl;
        
        MainFuncNodeInfo currInfo;
        currInfo.className = classNameVal;
        currInfo.funcName  = fname;
        currInfo.astNode   = f;

        auto pBase   = m_baseClassInfo.find(classNameVal);
        //auto pCompos = m_composedClassInfo.find(classNameVal); (dowe need this ???)

        if(classNameVal == MAIN_CLASS_NAME)
          mci.funControls[fname] = currInfo;
        else if(pBase != m_baseClassInfo.end())
        {          
          auto pInfo = pBase->second.funControls.find(fname);
          if(pInfo == pBase->second.funControls.end())
            pBase->second.funControls[fname] = currInfo;
          else
            std::cout << "  [InitialPassRecursiveASTVisitor]: control function error for base class '" << classNameVal << "'" << std::endl;
        }
      }
      else
        std::cout << fname.c_str();
      std::cout << std::endl;
    }
    else if(attr == CPP11_ATTR::ATTR_SETTER)
    {
      mci.m_setters[fname] = f;
    }
    else
    {
      //std::cout << "  --> found member func " <<  thisTypeName.c_str() << "::" << fname.c_str() << std::endl;
    }
  }

  return true; // returning false aborts the traversal
}

kslicer::DataMemberInfo kslicer::ExtractMemberInfo(clang::FieldDecl* fd, const clang::ASTContext& astContext)
{
  return ExtractMemberInfo(fd->getName().str(), fd->getType(), astContext);
}

kslicer::DataMemberInfo kslicer::ExtractMemberInfo(const std::string& a_name, const clang::QualType qt, const clang::ASTContext& astContext)
{
  kslicer::DataMemberInfo member;
  member.name        = a_name;
  member.type        = qt.getAsString();
  member.kind        = kslicer::GetKindOfType(qt);
  member.sizeInBytes = 0;
  member.offsetInTargetBuffer = 0;
  member.isConst     = qt.isConstQualified();
  member.isHostOnly  = kslicer::IsHostOnlyMemberType(qt.getCanonicalType().getAsString()); // canonical: 'Pipeline' after 'using LiteRS::Pipeline' is 'LiteRS::Pipeline'

  // now we should check werther this field is std::vector<XXX> or just XXX;
  //
  const clang::Type* fieldTypePtr = qt.getTypePtr();
  assert(fieldTypePtr != nullptr);

  auto typeDecl = fieldTypePtr->getAsRecordDecl();
  if(fieldTypePtr->isConstantArrayType())
  {
    auto arrayType = clang::dyn_cast<clang::ConstantArrayType>(fieldTypePtr);
    assert(arrayType != nullptr);
    clang::QualType qtOfElem = arrayType->getElementType();
    member.containerDataType = qtOfElem.getAsString();
    member.arraySize         = arrayType->getSize().getLimitedValue();
    auto typeInfo      = astContext.getTypeInfo(qt);
    member.sizeInBytes = typeInfo.Width / 8;
    member.isArray     = true;
    member.kind        = kslicer::DATA_KIND::KIND_POD;
  }
  else if (typeDecl != nullptr && clang::isa<clang::ClassTemplateSpecializationDecl>(typeDecl))
  {
    member.isContainer = true;
    auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
    member.pContainerDataTypeDeclIfRecord = kslicer::SplitContainerTypes(specDecl, member.containerType, member.containerDataType);

    // keep the alias name of a struct element type ('std::vector<CRT_AABB>' with 'using CRT_AABB = LiteMath::Box4f;'):
    // the canonical name is 'LiteMath::Box4f' and its namespace is cut off in generated host code, while the alias is visible
    // in host code and is put to shaders as well
    //
    if(const auto* pSpecType = qt->getAs<clang::TemplateSpecializationType>())
    {
      const unsigned dataArgId = (kslicer::IsHashMapContainer(member.containerType) && pSpecType->template_arguments().size() > 1) ? 1 : 0;
      if(pSpecType->template_arguments().size() > dataArgId && pSpecType->template_arguments()[dataArgId].getKind() == clang::TemplateArgument::Type)
      {
        const clang::QualType argType = pSpecType->template_arguments()[dataArgId].getAsType();
        const auto* pAlias = argType->getAs<clang::TypedefType>();
        if(pAlias != nullptr && argType.getCanonicalType()->isRecordType() &&
           !astContext.getSourceManager().isInSystemHeader(pAlias->getDecl()->getLocation()))
          member.containerDataType = pAlias->getDecl()->getNameAsString();
      }
    }

    // std::vector<float3> or std::vector<{float2,float}>: std430 adds padding which C++ doesn't have, scalar layout is used for such buffers
    //
    if(!kslicer::IsHashMapContainer(member.containerType) && specDecl->getTemplateArgs().size() > 0 &&
       specDecl->getTemplateArgs()[0].getKind() == clang::TemplateArgument::Type)
      member.containerScalarLayout = kslicer::NeedScalarLayout(specDecl->getTemplateArgs()[0].getAsType(), astContext);

    if(kslicer::IsHashMapContainer(member.containerType) && specDecl->getTemplateArgs().size() > 1)
    {
      const clang::QualType valueType = specDecl->getTemplateArgs()[1].getAsType();
      member.containerKeyType   = specDecl->getTemplateArgs()[0].getAsType().getCanonicalType().getAsString();
      member.containerDataSize  = astContext.getTypeSizeInChars(valueType).getQuantity();
      member.containerDataAlign = kslicer::GetStd430Alignment(valueType, astContext);
    }
  }
  else
  {
    auto typeInfo      = astContext.getTypeInfo(qt);
    member.sizeInBytes = typeInfo.Width / 8;
    if(qt->isRecordType()) // struct members of the class in UBO, like 'Camera m_cam;' with 'float3' fields
      member.scalarLayout = kslicer::NeedScalarLayout(qt, astContext);
  }
  if(!qt->isIncompleteType() && !qt->isDependentType())
    member.alignInBytes = astContext.getTypeAlignInChars(qt).getQuantity();

  if(member.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED ||
     member.kind == kslicer::DATA_KIND::KIND_TEXTURE_SAMPLER_COMBINED_ARRAY ||
     member.kind == kslicer::DATA_KIND::KIND_ACCEL_STRUCT)
  {
    member.isContainer = true; // for plain pointer members of special objects
    // #TODO: get correct container type ... probably we need it ))
  }

  auto pRecordType = fieldTypePtr->getAsStructureType();
  if(pRecordType != nullptr)
    member.pTypeDeclIfRecord = pRecordType->getDecl();

  // ISPC: structs with 2- and 3-component vectors in member vectors and POD members are converted to ISPC layout
  //
  if(member.isContainer && typeDecl != nullptr && clang::isa<clang::ClassTemplateSpecializationDecl>(typeDecl) && !kslicer::IsHashMapContainer(member.containerType))
  {
    auto specDecl = clang::dyn_cast<clang::ClassTemplateSpecializationDecl>(typeDecl);
    if(specDecl->getTemplateArgs().size() > 0 && specDecl->getTemplateArgs()[0].getKind() == clang::TemplateArgument::Type)
      member.ispcConvType = kslicer::CollectRecordsISPC(specDecl->getTemplateArgs()[0].getAsType(), member.ispcRecords);
  }
  else if(!member.isContainer && !member.isArray)
    member.ispcConvType = kslicer::CollectRecordsISPC(qt, member.ispcRecords);

  return member;
}


bool kslicer::InitialPassRecursiveASTVisitor::VisitFieldDecl(FieldDecl* fd)
{
  const clang::RecordDecl* rd = fd->getParent();
  const clang::QualType    qt = fd->getType();

  const std::string& thisTypeName = ClearTypeName(rd->getName().str());
  const auto pCompos = m_composedClassInfo.find(thisTypeName);
  const auto pBase   = m_baseClassInfo.find(thisTypeName);

  if(thisTypeName == MAIN_CLASS_NAME)
  {
    DataMemberInfo member = ExtractMemberInfo(fd, m_astContext);
    if(member.isPointer) // we ignore pointers due to we can't pass them to GPU correctly
      return true;
    //std::cout << "  found data member: " << fd->getName().str().c_str() << " of type\t" << qt.getAsString().c_str() << ", isPOD = " << qt.isCXX11PODType(m_astContext) << std::endl;
    mci.dataMembers[member.name] = member;
  }
  else if(pCompos != m_composedClassInfo.end())
  {
    DataMemberInfo member = ExtractMemberInfo(fd, m_astContext);
    if(member.isPointer) // we ignore pointers due to we can't pass them to GPU correctly
      return true;
    pCompos->second.dataMembers[member.name] = member;
  }
  else if(pBase != m_baseClassInfo.end())
  {
    DataMemberInfo member = ExtractMemberInfo(fd, m_astContext);
    if(member.isPointer) // we ignore pointers due to we can't pass them to GPU correctly
      return true;
    pBase->second.dataMembers[member.name] = member;
  }

  return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool kslicer::InitialPassASTConsumer::HandleTopLevelDecl(DeclGroupRef d)
{
  typedef DeclGroupRef::iterator iter;
  for (iter b = d.begin(), e = d.end(); b != e; ++b) {
    //rv0.TraverseDecl(*b);
    rv.TraverseDecl(*b);
  }
  return true; // keep going
}

#include <filesystem>
namespace fs = std::filesystem;

void kslicer::CheckInterlanIncInExcludedFolders(const std::vector<fs::path>& a_folders)
{
  std::vector<std::string> stopList;
  stopList.push_back("LiteMath.h");
  stopList.push_back("half.hpp");
  stopList.push_back("LiteMathGPU.h");
  stopList.push_back("aligned_alloc.h");
  stopList.push_back("Image2d.h");

  for(const auto path : a_folders) {
    for (const auto& entry : fs::directory_iterator(path)) {
      if(entry.is_directory())
        continue;
      const std::string fileName = entry.path().u8string();
      bool found = false;
      for(const auto fname : stopList) {
        if(fileName.find(fname) != std::string::npos) {
          std::cout << "[kslicer]: ALERT! --> found '" << fname.c_str() << "' in folder '" << path.c_str() << "'" << std::endl;
          std::cout << "[kslicer]: Please use '" << fname.c_str() << "' from one of the folders in the 'IncludeToShaders' list" << std::endl;
          exit(0);
        }
      }
    }
  }
}
