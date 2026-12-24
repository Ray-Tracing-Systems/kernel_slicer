{# atomics of kernels and member functions: in ordinary kernels ({{MainClassFile}}{{CudaExt}}) and in OptiX programs #}
  __device__ inline float atomicMin(float* address, float val)
  {
    int* addr_as_int = (int*)address;
    int old = *addr_as_int;
    int expected;
    do {
      expected = old;
      if(val >= __int_as_float(old))
        break;
      old = atomicCAS(addr_as_int, expected, __float_as_int(val));
    } while (expected != old);
    return __int_as_float(old);
  }

  __device__ inline float atomicMax(float* address, float val)
  {
    int* addr_as_int = (int*)address;
    int old = *addr_as_int;
    int expected;
    do {
      expected = old;
      if(val <= __int_as_float(old))
        break;
      old = atomicCAS(addr_as_int, expected, __float_as_int(val));
    } while (expected != old);
    return __int_as_float(old);
  }

  // the overloads above hide ::atomicMin and ::atomicMax inside this namespace: bring the CUDA ones back
  using ::atomicAdd;
  using ::atomicMin;
  using ::atomicMax;

  // per-component atomics for LiteMath vectors (reduction of a vector member to the UBO)
  template<typename S, int N, typename V> __device__ inline void atomicAddN(V* a_addr, const V& a_val) { S* p = reinterpret_cast<S*>(a_addr); const S* v = reinterpret_cast<const S*>(&a_val); for(int i=0;i<N;i++) atomicAdd(p+i, v[i]); }
  template<typename S, int N, typename V> __device__ inline void atomicMinN(V* a_addr, const V& a_val) { S* p = reinterpret_cast<S*>(a_addr); const S* v = reinterpret_cast<const S*>(&a_val); for(int i=0;i<N;i++) atomicMin(p+i, v[i]); }
  template<typename S, int N, typename V> __device__ inline void atomicMaxN(V* a_addr, const V& a_val) { S* p = reinterpret_cast<S*>(a_addr); const S* v = reinterpret_cast<const S*>(&a_val); for(int i=0;i<N;i++) atomicMax(p+i, v[i]); }
  __device__ inline void atomicAdd(LiteMath::float2* a_addr, LiteMath::float2 a_val) { atomicAddN<float,2>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::float2* a_addr, LiteMath::float2 a_val) { atomicMinN<float,2>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::float2* a_addr, LiteMath::float2 a_val) { atomicMaxN<float,2>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::float3* a_addr, LiteMath::float3 a_val) { atomicAddN<float,3>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::float3* a_addr, LiteMath::float3 a_val) { atomicMinN<float,3>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::float3* a_addr, LiteMath::float3 a_val) { atomicMaxN<float,3>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::float4* a_addr, LiteMath::float4 a_val) { atomicAddN<float,4>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::float4* a_addr, LiteMath::float4 a_val) { atomicMinN<float,4>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::float4* a_addr, LiteMath::float4 a_val) { atomicMaxN<float,4>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::int2* a_addr, LiteMath::int2 a_val) { atomicAddN<int,2>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::int2* a_addr, LiteMath::int2 a_val) { atomicMinN<int,2>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::int2* a_addr, LiteMath::int2 a_val) { atomicMaxN<int,2>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::int3* a_addr, LiteMath::int3 a_val) { atomicAddN<int,3>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::int3* a_addr, LiteMath::int3 a_val) { atomicMinN<int,3>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::int3* a_addr, LiteMath::int3 a_val) { atomicMaxN<int,3>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::int4* a_addr, LiteMath::int4 a_val) { atomicAddN<int,4>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::int4* a_addr, LiteMath::int4 a_val) { atomicMinN<int,4>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::int4* a_addr, LiteMath::int4 a_val) { atomicMaxN<int,4>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::uint2* a_addr, LiteMath::uint2 a_val) { atomicAddN<unsigned int,2>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::uint2* a_addr, LiteMath::uint2 a_val) { atomicMinN<unsigned int,2>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::uint2* a_addr, LiteMath::uint2 a_val) { atomicMaxN<unsigned int,2>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::uint3* a_addr, LiteMath::uint3 a_val) { atomicAddN<unsigned int,3>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::uint3* a_addr, LiteMath::uint3 a_val) { atomicMinN<unsigned int,3>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::uint3* a_addr, LiteMath::uint3 a_val) { atomicMaxN<unsigned int,3>(a_addr, a_val); }
  __device__ inline void atomicAdd(LiteMath::uint4* a_addr, LiteMath::uint4 a_val) { atomicAddN<unsigned int,4>(a_addr, a_val); }
  __device__ inline void atomicMin(LiteMath::uint4* a_addr, LiteMath::uint4 a_val) { atomicMinN<unsigned int,4>(a_addr, a_val); }
  __device__ inline void atomicMax(LiteMath::uint4* a_addr, LiteMath::uint4 a_val) { atomicMaxN<unsigned int,4>(a_addr, a_val); }
