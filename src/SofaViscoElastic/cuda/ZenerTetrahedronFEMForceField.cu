/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  ZenerTetrahedronFEMForceField: modified Zener (Maxwell arm + flow dashpot)  *
*  on top of SofaCUDA's corotational CudaTetrahedronFEMForceField.             *
*  LGPL 2.1.                                                                   *
******************************************************************************/
#include <sofa/gpu/cuda/CudaCommon.h>
#include <sofa/gpu/cuda/CudaMath.h>
#include "cuda.h"
#include <sofa/gpu/cuda/mycuda.h>
#include <SofaViscoElastic/cuda/ZenerKernelBody.h>

#if defined(__cplusplus)
namespace sofa
{
namespace gpu
{
namespace cuda
{
#endif

extern "C"
{
    void ZenerTetraFEMCuda3f_addForce(unsigned int nbElem, const void* elems, const void* rotations,
                                      const void* params, void* history, void* f, const void* x,
                                      int stride, double dt, double dtUpdate);
    void ZenerTetraFEMCuda3f_addDForce(unsigned int nbElem, const void* elems, const void* rotations,
                                       const void* params, void* df, const void* dx,
                                       int stride, double dt, double factor);
#ifdef SOFA_GPU_CUDA_DOUBLE
    void ZenerTetraFEMCuda3d_addForce(unsigned int nbElem, const void* elems, const void* rotations,
                                      const void* params, void* history, void* f, const void* x,
                                      int stride, double dt, double dtUpdate);
    void ZenerTetraFEMCuda3d_addDForce(unsigned int nbElem, const void* elems, const void* rotations,
                                       const void* params, void* df, const void* dx,
                                       int stride, double dt, double factor);
#endif
}

using sofacudazener::ZenerGPUElement;

struct ZenerAtomicAdd
{
    __device__ __forceinline__ void operator()(float* p, float v) const { atomicAdd(p, v); }
    __device__ __forceinline__ void operator()(double* p, double v) const
    {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
        atomicAdd(p, v);
#else   // no native double atomicAdd before compute capability 6.0
        unsigned long long int* a = (unsigned long long int*)p;
        unsigned long long int old = *a, assumed;
        do {
            assumed = old;
            old = atomicCAS(a, assumed, __double_as_longlong(v + __longlong_as_double(assumed)));
        } while (assumed != old);
#endif
    }
};

template<class real>
__global__ void ZenerTetraFEM_addForce_kernel(int nbElem, const ZenerGPUElement<real,BSIZE>* elems,
                                              const real* rotations, const real* params, real* history,
                                              real* f, const real* x, int stride, real dt, real dtUpdate)
{
    if (blockIdx.x * BSIZE + threadIdx.x >= nbElem) return;
    sofacudazener::zenerElementAddForce<real,BSIZE>(blockIdx.x, threadIdx.x, elems, rotations, params,
                                                    history, f, x, stride, dt, dtUpdate, ZenerAtomicAdd());
}

template<class real>
__global__ void ZenerTetraFEM_addDForce_kernel(int nbElem, const ZenerGPUElement<real,BSIZE>* elems,
                                               const real* rotations, const real* params,
                                               real* df, const real* dx, int stride, real dt, real factor)
{
    if (blockIdx.x * BSIZE + threadIdx.x >= nbElem) return;
    sofacudazener::zenerElementAddDForce<real,BSIZE>(blockIdx.x, threadIdx.x, elems, rotations, params,
                                                     df, dx, stride, dt, factor, ZenerAtomicAdd());
}

//////////////////////
// CPU-side methods //
//////////////////////

template<class real>
static void ZenerTetraFEM_addForce_launch(unsigned int nbElem, const void* elems, const void* rotations,
                                          const void* params, void* history, void* f, const void* x,
                                          int stride, double dt, double dtUpdate)
{
    if (nbElem == 0) return;
    dim3 threads(BSIZE, 1);
    dim3 grid((nbElem + BSIZE - 1) / BSIZE, 1);
    ZenerTetraFEM_addForce_kernel<real><<< grid, threads >>>(nbElem, (const ZenerGPUElement<real,BSIZE>*)elems,
            (const real*)rotations, (const real*)params, (real*)history, (real*)f, (const real*)x,
            stride, (real)dt, (real)dtUpdate);
    mycudaDebugError("ZenerTetraFEM_addForce_kernel");
}

template<class real>
static void ZenerTetraFEM_addDForce_launch(unsigned int nbElem, const void* elems, const void* rotations,
                                           const void* params, void* df, const void* dx,
                                           int stride, double dt, double factor)
{
    if (nbElem == 0) return;
    dim3 threads(BSIZE, 1);
    dim3 grid((nbElem + BSIZE - 1) / BSIZE, 1);
    ZenerTetraFEM_addDForce_kernel<real><<< grid, threads >>>(nbElem, (const ZenerGPUElement<real,BSIZE>*)elems,
            (const real*)rotations, (const real*)params, (real*)df, (const real*)dx,
            stride, (real)dt, (real)factor);
    mycudaDebugError("ZenerTetraFEM_addDForce_kernel");
}

void ZenerTetraFEMCuda3f_addForce(unsigned int nbElem, const void* elems, const void* rotations,
                                  const void* params, void* history, void* f, const void* x,
                                  int stride, double dt, double dtUpdate)
{
    ZenerTetraFEM_addForce_launch<float>(nbElem, elems, rotations, params, history, f, x, stride, dt, dtUpdate);
}

void ZenerTetraFEMCuda3f_addDForce(unsigned int nbElem, const void* elems, const void* rotations,
                                   const void* params, void* df, const void* dx,
                                   int stride, double dt, double factor)
{
    ZenerTetraFEM_addDForce_launch<float>(nbElem, elems, rotations, params, df, dx, stride, dt, factor);
}

#ifdef SOFA_GPU_CUDA_DOUBLE
void ZenerTetraFEMCuda3d_addForce(unsigned int nbElem, const void* elems, const void* rotations,
                                  const void* params, void* history, void* f, const void* x,
                                  int stride, double dt, double dtUpdate)
{
    ZenerTetraFEM_addForce_launch<double>(nbElem, elems, rotations, params, history, f, x, stride, dt, dtUpdate);
}

void ZenerTetraFEMCuda3d_addDForce(unsigned int nbElem, const void* elems, const void* rotations,
                                   const void* params, void* df, const void* dx,
                                   int stride, double dt, double factor)
{
    ZenerTetraFEM_addDForce_launch<double>(nbElem, elems, rotations, params, df, dx, stride, dt, factor);
}
#endif // SOFA_GPU_CUDA_DOUBLE

#if defined(__cplusplus)
} // namespace cuda
} // namespace gpu
} // namespace sofa
#endif
