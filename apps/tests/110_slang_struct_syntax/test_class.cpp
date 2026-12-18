#include "test_class.h"

void StructSyntax::kernel1D_Run(uint a_size, float* a_out)
{
  for(uint i = 0; i < a_size; i++)
  {
    const float u = float(i)/float(a_size);
    Ray ray(Vec3f(u, 1.0f, 0.0f) + Vec3f(0.5f)*u,
            Vec3f(0.0f, 0.0f, 1.0f), u*0.25f);
    const uint kind = (i % 2 == 0) ? uint(Shape::kFirst) : uint(Shape::kBoth);
    a_out[i] = m_shape.Eval(ray.org.x) + ray.tmin + float(kind);
  }
}

void StructSyntax::Run(uint a_size, float* a_out) { kernel1D_Run(a_size, a_out); }
