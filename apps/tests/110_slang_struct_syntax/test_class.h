#pragma once
#include <vector>
#include <cstdint>

#include "LiteMath.h"
using LiteMath::float3;
using LiteMath::uint;
typedef LiteMath::float3 Vec3f;

// C++ syntax of user types and their methods which does not exist in Slang:
// (1) 'class' with access specifiers ==> 'struct' without them;
// (2) local constant references: 'const Coeffs& c = mCoeffs;' ==> 'const Coeffs c = mCoeffs;';
// (3) qualified names of enumerators: 'Shape::kBoth' ==> 'kBoth' (enumerators are global constants in shaders);
// (4) direct initialization with a constructor: 'Ray ray(a, b, c);' ==> 'Ray ray = Ray(a, b, c);',
//     but temporary objects of typedef types, 'Vec3f(x)', are not variables.

struct Coeffs
{
  float a, b, c;
};

class Shape
{
public:
  enum Kind
  {
    kFirst  = 1,
    kSecond = 2,
    kBoth   = (kFirst | kSecond)
  };

  Shape() {}
  
  float Eval(float x) const
  {
    const Coeffs& c = mCoeffs;
    float res = c.a*x*x + c.b*x + c.c;
    if(mKind & Shape::kSecond)
      res = res*2.0f;
    return res;
  }

  void Setup(float a, float b, float c, uint kind) { mCoeffs.a = a; mCoeffs.b = b; mCoeffs.c = c; mKind = kind; }

private:
  Coeffs mCoeffs;
  uint   mKind;
};

struct Ray
{
  Ray() {}
  Ray(const Vec3f& aOrg, const Vec3f& aDir, float aTMin) : org(aOrg), dir(aDir), tmin(aTMin) {}
  Vec3f org;
  Vec3f dir;
  float tmin;
};

class StructSyntax
{
public:
  StructSyntax() { m_shape.Setup(1.0f, -2.0f, 0.5f, Shape::kBoth); }
  virtual void Run(uint a_size, float* a_out [[size("a_size")]]);
  virtual void CommitDeviceData() {}
  virtual void GetExecutionTime(const char* a_funcName, float a_out[4]) {}
protected:
  virtual void kernel1D_Run(uint a_size, float* a_out);
  Shape m_shape;
};
