#include "test_class.h"

StructLayouts::StructLayouts()
{
  m_lights.resize(7);
  for(size_t i = 0; i < m_lights.size(); i++)
  {
    const float f = float(i);
    m_lights[i].intensity = 0.5f + 0.25f*f;
    m_lights[i].color     = float4(1.0f + f, 2.0f - f, 0.5f*f, 1.0f);
    m_lights[i].size      = float2(0.25f*f, 3.0f + f);
    m_lights[i].pos       = float3(f, -f, 2.0f*f);
  }

  m_records.resize(5);
  for(size_t i = 0; i < m_records.size(); i++)
  {
    const float f = float(i);
    m_records[i].src.weight = f;
    m_records[i].src.uv     = float2(0.5f*f, -0.5f*f);
    m_records[i].src.normal = float3(0.0f, 1.0f, f);
    m_records[i].src.id     = uint(i);
    m_records[i].scale      = 10.0f + f;
    m_records[i].light      = m_lights[i];
    m_records[i].light.pos  = float3(100.0f*f, 10.0f, -1.0f);
  }

  m_mainLight.intensity = 2.0f;
  m_mainLight.color     = float4(0.1f, 0.2f, 0.3f, 0.4f);
  m_mainLight.size      = float2(4.0f, 8.0f);
  m_mainLight.pos       = float3(-1.0f, 0.5f, 0.25f);
  m_offset              = float2(0.125f, -0.25f);
  m_gain                = 3.0f;
}

void StructLayouts::Process(const Sample* a_in, Record* a_out, uint a_size)
{
  kernel1D_Process(a_in, a_out, a_size);
}

void StructLayouts::kernel1D_Process(const Sample* a_in, Record* a_out, uint a_size)
{
  for(uint i = 0; i < a_size; i++)
  {
    const Sample s    = a_in[i];
    const Light  l    = m_lights[s.id % uint(m_lights.size())];
    const Record base = m_records[i % uint(m_records.size())];

    Record r;
    r.src         = s;
    r.src.uv      = s.uv + m_offset + base.src.uv;
    r.src.normal  = s.normal*l.intensity + m_mainLight.pos;
    r.src.weight  = s.weight*m_gain + base.scale;
    r.scale       = l.size.x*s.weight + m_mainLight.size.y;
    const Light copy  = {l.intensity, l.color, l.size, l.pos}; // aggregate initialization: zeros for padding fields in shaders
    const Light empty = {};
    r.light       = copy;
    r.light.size += empty.size;
    r.light.color = l.color*m_mainLight.intensity + base.light.color;
    r.light.pos   = l.pos + base.light.pos;
    a_out[i] = r;
  }
}
