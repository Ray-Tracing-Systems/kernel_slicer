#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
{% if Kernel.NeedTexArray %}
#extension GL_EXT_nonuniform_qualifier : require
{% endif %}
{% if (existsIn(Kernel, "UseScalarLayout") and Kernel.UseScalarLayout) or UBO.UBOScalarLayout %}
#extension GL_EXT_scalar_block_layout : require
{% endif %}
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Graphics pipeline, {% if Kernel.GPStage == 1 %}vertex shader '{% else %}pixel shader '{% endif %}{{Kernel.Name}}'. Bindings of this shader are in descriptor set {{Kernel.DSetId}}.
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

{% include "common_generated.glsl" %}

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

{% if Kernel.GPStage == 1 %}
layout( push_constant ) uniform kernelArgs
{
  {% for UserArg in Kernel.UserArgs %}
  {{UserArg.Type}} {{UserArg.Name}};
  {% endfor %}
  uint gpDummy;
} kgenArgs;

{% if Kernel.GPHasFlat %}
layout(location = 0) out GPVaryingsBlock // output of vertex shader and input of pixel shader: '{{Kernel.GPVaryings}}' and not interpolated '{{Kernel.GPFlat}}'
{
  {% for Field in Kernel.GPVaryingFields %}
  {{Field.Type}} v_{{Field.Name}};
  {% endfor %}
  {% for Field in Kernel.GPFlatFields %}
  flat {{Field.Type}} f_{{Field.Name}};
  {% endfor %}
} gpVaryingsBlock;

{% else if Kernel.GPHasVaryings %}
layout(location = 0) out {{Kernel.GPVaryings}} gpVaryings; // output of vertex shader and input of pixel shader, must be the same in both shaders

{% endif %}
void main()
{
  gl_PointSize = 1.0; // LiteRS::PolygonMode::POINT draws vertices as pixels
  {% if Kernel.GPHasFlat %}
  {{Kernel.GPVaryings}} varyings;
  {{Kernel.GPFlat}} flatData;
  gl_Position = {{Kernel.GPFuncName}}(uint(gl_VertexIndex){% if Kernel.GPInstanced %}, uint(gl_InstanceIndex){% endif %}{% for UserArg in Kernel.UserArgs %}, kgenArgs.{{UserArg.Name}}{% endfor %}, varyings, flatData);
  {% for Field in Kernel.GPVaryingFields %}
  gpVaryingsBlock.v_{{Field.Name}} = varyings.{{Field.Name}};
  {% endfor %}
  {% for Field in Kernel.GPFlatFields %}
  gpVaryingsBlock.f_{{Field.Name}} = flatData.{{Field.Name}};
  {% endfor %}
  {% else if Kernel.GPHasVaryings %}
  {{Kernel.GPVaryings}} varyings;
  gl_Position = {{Kernel.GPFuncName}}(uint(gl_VertexIndex){% if Kernel.GPInstanced %}, uint(gl_InstanceIndex){% endif %}{% for UserArg in Kernel.UserArgs %}, kgenArgs.{{UserArg.Name}}{% endfor %}, varyings);
  gpVaryings  = varyings;
  {% else %}
  gl_Position = {{Kernel.GPFuncName}}(uint(gl_VertexIndex){% if Kernel.GPInstanced %}, uint(gl_InstanceIndex){% endif %}{% for UserArg in Kernel.UserArgs %}, kgenArgs.{{UserArg.Name}}{% endfor %});
  {% endif %}
}
{% else %}
{% if Kernel.GPHasFlat %}
layout(location = 0) in GPVaryingsBlock // output of vertex shader and input of pixel shader: '{{Kernel.GPVaryings}}' and not interpolated '{{Kernel.GPFlat}}'
{
  {% for Field in Kernel.GPVaryingFields %}
  {{Field.Type}} v_{{Field.Name}};
  {% endfor %}
  {% for Field in Kernel.GPFlatFields %}
  flat {{Field.Type}} f_{{Field.Name}};
  {% endfor %}
} gpVaryingsBlock;
{% else if Kernel.GPHasVaryings %}
layout(location = 0) in {{Kernel.GPVaryings}} gpVaryings; // output of vertex shader and input of pixel shader, must be the same in both shaders
{% endif %}

{% for Out in Kernel.GPOutputs %}
layout(location = {{loop.index}}) out {{Out.Type}} gpOut_{{Out.Name}};
{% endfor %}

uint GPPackRGBA8(vec4 a_color) // RGBA8 targets (Image2D<uint32_t>) are R32_UINT images, R is in the lowest byte as on CPU
{
  const uvec4 c = uvec4(clamp(a_color, 0.0f, 1.0f)*255.0f + 0.5f);
  return c.x | (c.y << 8) | (c.z << 16) | (c.w << 24);
}

void main()
{
  {% if Kernel.GPHasFlat %}
  {{Kernel.GPVaryings}} gpVaryings;
  {{Kernel.GPFlat}} gpFlat;
  {% for Field in Kernel.GPVaryingFields %}
  gpVaryings.{{Field.Name}} = gpVaryingsBlock.v_{{Field.Name}};
  {% endfor %}
  {% for Field in Kernel.GPFlatFields %}
  gpFlat.{{Field.Name}} = gpVaryingsBlock.f_{{Field.Name}};
  {% endfor %}
  {% endif %}
  {% if Kernel.GPOutputIsStruct %}
  const {{Kernel.GPOutputType}} psOut = {{Kernel.GPFuncName}}({% if Kernel.GPHasVaryings %}gpVaryings{% endif %}{% if Kernel.GPHasFlat %}, gpFlat{% endif %});
  {% for Out in Kernel.GPOutputs %}
  gpOut_{{Out.Name}} = {% if Out.PackRGBA8 %}GPPackRGBA8(psOut.{{Out.Name}}){% else %}psOut.{{Out.Name}}{% endif %};
  {% endfor %}
  {% else %}
  gpOut_color0 = {% if Kernel.GPOutputs.0.PackRGBA8 %}GPPackRGBA8({{Kernel.GPFuncName}}({% if Kernel.GPHasVaryings %}gpVaryings{% endif %}{% if Kernel.GPHasFlat %}, gpFlat{% endif %})){% else %}{{Kernel.GPFuncName}}({% if Kernel.GPHasVaryings %}gpVaryings{% endif %}{% if Kernel.GPHasFlat %}, gpFlat{% endif %}){% endif %};
  {% endif %}
}
{% endif %}
