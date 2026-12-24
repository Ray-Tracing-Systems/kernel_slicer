#include "flying.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <unordered_map>

#include "hydraxml.h"
#include "cmesh4.h"

static float4 MaterialColor(pugi::xml_node a_mat) // diffuse color, or reflection color for pure mirrors and glass
{
  if(a_mat.child(L"diffuse").child(L"color"))
  {
    const float3 c = hydra_xml::readval3f(a_mat.child(L"diffuse").child(L"color"));
    return float4(c.x, c.y, c.z, 0.0f);
  }
  if(a_mat.child(L"reflectivity").child(L"color"))
  {
    const float3 c = hydra_xml::readval3f(a_mat.child(L"reflectivity").child(L"color"))*0.7f;
    return float4(c.x, c.y, c.z, 0.0f);
  }
  return float4(0.5f, 0.5f, 0.5f, 0.0f);
}

bool FlyingRender::LoadScene(const char* a_scenePath)
{
  hydra_xml::HydraScene scene;
  if(scene.LoadState(a_scenePath) != 0)
  {
    std::cout << "[FlyingRender::LoadScene]: can't load scene '" << a_scenePath << "'" << std::endl;
    return false;
  }

  std::unordered_map<uint32_t, float4> materials;
  for(auto matNode : scene.MaterialNodes())
    materials[matNode.attribute(L"id").as_uint()] = MaterialColor(matNode);

  std::vector< std::vector<int32_t> > remapLists;
  for(auto remap : scene.RemapLists())
    remapLists.push_back(remap);

  // meshes: common vertex and index buffers, indices stay local to each mesh
  //
  m_pAccelStruct->ClearGeom();
  std::vector<std::string> meshNames;
  std::vector<uint32_t>    meshMaterial;
  for(auto geomNode : scene.GeomNodes())
    meshNames.push_back(hydra_xml::ws2s(geomNode.attribute(L"name").as_string()));

  m_positions.clear();
  m_normals.clear();
  m_indices.clear();
  m_meshNum = 0;
  for(auto meshPath : scene.MeshFiles())
  {
    if(m_meshNum >= MAX_MESHES)
    {
      std::cout << "[FlyingRender::LoadScene]: too many meshes, max is " << MAX_MESHES << std::endl;
      return false;
    }
    const cmesh4::SimpleMesh mesh = cmesh4::LoadMeshFromVSGF(meshPath.c_str());
    if(mesh.VerticesNum() == 0)
    {
      std::cout << "[FlyingRender::LoadScene]: can't load mesh '" << meshPath << "'" << std::endl;
      return false;
    }
    m_meshFirstIndex[m_meshNum] = uint32_t(m_indices.size());
    m_meshIndexNum  [m_meshNum] = uint32_t(mesh.IndicesNum());
    m_meshVertOffset[m_meshNum] = uint32_t(m_positions.size());
    m_positions.insert(m_positions.end(), mesh.vPos4f.begin(),  mesh.vPos4f.end());
    m_normals.insert  (m_normals.end(),   mesh.vNorm4f.begin(), mesh.vNorm4f.end());
    m_indices.insert  (m_indices.end(),   mesh.indices.begin(), mesh.indices.end());
    meshMaterial.push_back(mesh.matIndices.empty() ? 0u : mesh.matIndices[0]); // one material per mesh is enough here

    const uint32_t geomId = m_pAccelStruct->AddGeom_Triangles3f((const float*)mesh.vPos4f.data(), mesh.vPos4f.size(), mesh.indices.data(), mesh.indices.size(),
                                                                BUILD_HIGH, sizeof(float)*4);
    if(geomId != m_meshNum)
      std::cout << "[FlyingRender::LoadScene]: unexpected geom id " << geomId << std::endl;
    m_meshNum++;
  }

  // instances, sorted by meshes: instances of one mesh are drawn by one instanced draw call
  //
  std::vector<hydra_xml::Instance> instances;
  for(auto inst : scene.InstancesGeom())
    if(inst.geomId < m_meshNum)
      instances.push_back(inst);
  std::stable_sort(instances.begin(), instances.end(), [](const auto& a, const auto& b) { return a.geomId < b.geomId; });

  for(uint32_t mesh = 0; mesh < m_meshNum; mesh++)
    m_meshInstNum[mesh] = 0;

  m_instMatrix.resize(instances.size());
  m_instNormalMatrix.resize(instances.size());
  m_instColor.resize(instances.size());
  m_instMesh.resize(instances.size());
  m_instBaseMatrix.resize(instances.size());
  m_pAccelStruct->ClearScene();
  for(size_t i = 0; i < instances.size(); i++)
  {
    const auto&    inst = instances[i];
    const uint32_t mesh = inst.geomId;
    if(m_meshInstNum[mesh] == 0)
      m_meshFirstInst[mesh] = uint32_t(i);
    m_meshInstNum[mesh]++;

    uint32_t matId = meshMaterial[mesh];
    if(inst.rmapId < remapLists.size())
    {
      const auto& remap = remapLists[inst.rmapId];
      for(size_t j = 0; j + 1 < remap.size(); j += 2)
        if(remap[j] == int32_t(matId))
          matId = uint32_t(remap[j + 1]);
    }

    const bool isGround = (meshNames[mesh].find("plane") != std::string::npos);
    float4 color        = materials.count(matId) ? materials[matId] : float4(0.5f, 0.5f, 0.5f, 0.0f);
    color.w             = isGround ? 1.0f : 0.0f;

    m_instMatrix      [i] = inst.matrix;
    m_instNormalMatrix[i] = LiteMath::transpose(LiteMath::inverse4x4(inst.matrix));
    m_instColor       [i] = color;
    m_instMesh        [i] = mesh;
    m_instBaseMatrix  [i] = inst.matrix;
    m_pAccelStruct->AddInstance(mesh, inst.matrix);
  }
  m_pAccelStruct->CommitScene();

  for(uint32_t mesh = 0; mesh < m_meshNum; mesh++)
  {
    if(m_meshInstNum[mesh] == 0)
      m_meshFirstInst[mesh] = 0;
    std::cout << "[FlyingRender::LoadScene]: mesh " << mesh << " '" << meshNames[mesh].c_str() << "': " << m_meshIndexNum[mesh]/3 << " triangles, "
              << m_meshInstNum[mesh] << " instances" << std::endl;
  }

  // camera: the first one in the file
  //
  for(auto cam : scene.Cameras())
  {
    m_camPos   = float4(cam.pos[0], cam.pos[1], cam.pos[2], 1.0f);
    m_camView  = LiteMath::lookAt(float3(cam.pos[0], cam.pos[1], cam.pos[2]), float3(cam.lookAt[0], cam.lookAt[1], cam.lookAt[2]),
                                  float3(cam.up[0], cam.up[1], cam.up[2]));
    m_camFov   = cam.fov;
    m_camNear  = cam.nearPlane;
    m_camFar   = cam.farPlane;
    m_camLookAt = float3(cam.lookAt[0], cam.lookAt[1], cam.lookAt[2]);
    const float3 d = float3(cam.pos[0], cam.pos[1], cam.pos[2]) - m_camLookAt;
    m_camRadius = std::sqrt(d.x*d.x + d.z*d.z);
    m_camAngle  = std::atan2(d.x, d.z);
    m_camHeight = d.y;
    break;
  }

  const LiteMath::Box4f box = scene.GetSceneBBox();
  const float size = length(float3(box.boxMax.x - box.boxMin.x, box.boxMax.y - box.boxMin.y, box.boxMax.z - box.boxMin.z));
  if(std::isfinite(size) && size > 0.0f)
    m_sceneSize = size;
  m_sunDir    = normalize(m_sunDir);
  return true;
}

static inline float Hash01(uint32_t a_x) // a pseudo random number in [0, 1) for parameters of the motion of an instance
{
  uint32_t h = a_x*747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h)*277803737u;
  h = (h >> 22u) ^ h;
  return float(h & 0xFFFFFFu)*(1.0f/16777216.0f);
}

void FlyingRender::UpdateFrame(float a_time)
{
  // (1) camera: flies slowly around the point it looks at, a little up and down
  //
  const float  angle  = m_camAngle + 0.08f*a_time;
  const float  height = m_camHeight + 2.0f*std::sin(0.3f*a_time);
  const float3 eye    = m_camLookAt + float3(m_camRadius*std::sin(angle), height, m_camRadius*std::cos(angle));
  m_camPos   = float4(eye.x, eye.y, eye.z, 1.0f);
  m_camView  = LiteMath::lookAt(eye, m_camLookAt, float3(0.0f, 1.0f, 0.0f));
  m_viewProj = LiteMath::OpenglToVulkanProjectionMatrixFix()*LiteMath::perspectiveMatrix(m_camFov, m_aspect, m_camNear, m_camFar)*m_camView;

  // (2) objects (all instances except the ground): rise from their place on the ground, fly around it along a circle,
  //     swing up and down and spin around the vertical axis; parameters of the motion are random for every instance
  //
  const float twoPi = 6.2831853f;
  m_pAccelStruct->ClearScene();
  for(size_t i = 0; i < m_instBaseMatrix.size(); i++)
  {
    float4x4 m = m_instBaseMatrix[i];
    if(m_instColor[i].w == 0.0f) // not the ground
    {
      const float h0 = Hash01(uint32_t(4*i + 0)), h1 = Hash01(uint32_t(4*i + 1));
      const float h2 = Hash01(uint32_t(4*i + 2)), h3 = Hash01(uint32_t(4*i + 3));
      const float3 base   = float3(m.get_col(3).x, m.get_col(3).y, m.get_col(3).z);
      const float  rise   = std::min(a_time/2.0f, 1.0f);                       // takes off during the first 2 seconds
      const float  radius = 1.0f + 3.0f*h0;
      const float  speed  = (0.4f + 0.6f*h1)*(h2 < 0.5f ? 1.0f : -1.0f);       // radians per second, both directions
      const float  phase  = twoPi*h3;
      const float  orbit  = phase + speed*a_time;
      const float  lift   = rise*(2.5f + 1.5f*h2 + 1.0f*std::sin(1.5f*a_time*(0.5f + h0) + phase));
      const float3 offset = float3(radius*(std::cos(orbit) - std::cos(phase)), lift, radius*(std::sin(orbit) - std::sin(phase)));
      const float  spin   = (0.5f + h3)*(h1 < 0.5f ? 1.0f : -1.0f)*a_time;
      m = LiteMath::translate4x4(base + offset)*LiteMath::rotate4x4Y(spin)*LiteMath::translate4x4(base*(-1.0f))*m;
    }
    m_instMatrix      [i] = m;
    m_instNormalMatrix[i] = LiteMath::transpose(LiteMath::inverse4x4(m));
    m_pAccelStruct->AddInstance(m_instMesh[i], m);
  }
  m_pAccelStruct->CommitScene(); // TLAS is rebuilt, BLAS of meshes stay

  // (3) the changed data to the device (nothing to do on CPU)
  //
  UpdateMembersPlainData();
  UpdateMembersVectorData();
}
