#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
{% if Kernel.UseRayGen %}
#extension GL_EXT_ray_tracing : require 
{% if Kernel.UseMotionBlur %}
#extension GL_NV_ray_tracing_motion_blur : require
{% endif %}
{% else %}
#extension GL_EXT_ray_query : require
{% endif %}
{% if Kernel.NeedTexArray %}
#extension GL_EXT_nonuniform_qualifier : require
{% endif %}
{% if HasAllRefs %}
#extension GL_EXT_buffer_reference : require
{% endif %}
{% if UsePersistentThreads %}
#extension GL_KHR_shader_subgroup_arithmetic : require
{% endif %}
{% if Kernel.UseFloatAtomics %}
#extension GL_EXT_shader_atomic_float : require
{% endif %}
{% if (existsIn(Kernel, "UseScalarLayout") and Kernel.UseScalarLayout) or UBO.UBOScalarLayout %}
#extension GL_EXT_scalar_block_layout : require
{% endif %}

{% include "common_generated.glsl" %}
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
{% if not Kernel.UseRayGen %}
layout(local_size_x = {{Kernel.WGSizeX}}, local_size_y = {{Kernel.WGSizeY}}, local_size_z = {{Kernel.WGSizeZ}}) in;
{% endif %}
layout( push_constant ) uniform kernelArgs
{
  {% for UserArg in Kernel.UserArgs %} 
  {{UserArg.Type}} {{UserArg.Name}};
  {% endfor %}
  {{Kernel.threadSZType1}} {{Kernel.threadSZName1}}; 
  {{Kernel.threadSZType2}} {{Kernel.threadSZName2}}; 
  {{Kernel.threadSZType3}} {{Kernel.threadSZName3}}; 
  uint tFlagsMask;    
} kgenArgs;

///////////////////////////////////////////////////////////////// subkernels here
{% for sub in Kernel.Subkernels %}
{{sub.Decl}}
{
  {{sub.Source}}
}

{% endfor %}
///////////////////////////////////////////////////////////////// subkernels here

void main()
{
  ///////////////////////////////////////////////////////////////// prolog
  {% for TID in Kernel.ThreadIds %}
  const {{TID.Type}} {{TID.Name}} = {{TID.Type}}({% if Kernel.UseRayGen %}gl_LaunchIDEXT{% else %}gl_GlobalInvocationID{% endif %}[{{ loop.index }}]); 
  {% endfor %}
  {% if not UsePersistentThreads %}
  {% if Kernel.threadDim == 3 %}
  if({{Kernel.threadName1}} >= kgenArgs.{{Kernel.threadSZName1}} || {{Kernel.threadName2}} >= kgenArgs.{{Kernel.threadSZName2}} || {{Kernel.threadName3}} >= kgenArgs.{{Kernel.threadSZName3}})
    return;
  {% else if Kernel.threadDim == 2 %}
  if({{Kernel.threadName1}} >= kgenArgs.{{Kernel.threadSZName1}} || {{Kernel.threadName2}} >= kgenArgs.{{Kernel.threadSZName2}})
    return;
  {% else if Kernel.threadDim == 1 %}
  if({{Kernel.threadName1}} >= kgenArgs.{{Kernel.threadSZName1}})
    return;
  {% endif %}
  {% endif %}
  {% if UsePersistentThreads %}
  g_persistentTotalSize = kgenArgs.{{Kernel.threadSZName1}};
  {%endif%}
  ///////////////////////////////////////////////////////////////// prolog
  {# /*------------------------------------------------------------- KERNEL SOURCE ------------------------------------------------------------- */ #}
  {{Kernel.Source}}
  {# /*------------------------------------------------------------- KERNEL SOURCE ------------------------------------------------------------- */ #}
}
