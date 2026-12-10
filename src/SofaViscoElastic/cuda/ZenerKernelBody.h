/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  ZenerTetrahedronFEMForceField: modified Zener (Maxwell arm + flow dashpot)  *
*  on top of SofaCUDA's corotational CudaTetrahedronFEMForceField.             *
*  LGPL 2.1.                                                                   *
******************************************************************************/
/*  Body of the CUDA kernels, written for host and device so that the CPU
    tests run exactly the code of the kernels. */
#pragma once

#include <SofaViscoElastic/cuda/ZenerMath.h>

namespace sofacudazener
{

/// Mirror of SofaCUDA's GPUElement (CudaTetrahedronFEMForceField.cu/.h). The host
/// component checks with a static_assert that the sizes match.
template<class real, int BS>
struct ZenerGPUElement
{
    int ia[BS];
    int ib[BS];
    int ic[BS];
    int id[BS];
    real gamma_bx2[BS], mu2_bx2[BS];
    real bx[BS], cx[BS];
    real cy[BS], dx[BS], dy[BS], dz[BS];
    real Jbx_bx[BS], Jby_bx[BS], Jbz_bx[BS];
};

// Plugin buffers, per block of BS elements:
//   params  : [3][BS]  r = E_M/E_inf, 1/tau_M, 1/tau_F
//   history : [12][BS] e_v (6) then e_f (6), scaled strains, corotated frame
// SofaCUDA rotations (data.state), per block: [9][BS], Rt row major, rows = local axes
enum { ZENER_NPARAM = 3, ZENER_NHIST = 12 };

template<class real>
ZENER_HD void zenerToLocal(const real Rt[9], const real v[3], real p[3])
{
    p[0] = Rt[0]*v[0] + Rt[1]*v[1] + Rt[2]*v[2];
    p[1] = Rt[3]*v[0] + Rt[4]*v[1] + Rt[5]*v[2];
    p[2] = Rt[6]*v[0] + Rt[7]*v[1] + Rt[8]*v[2];
}

template<class real>
ZENER_HD void zenerToWorld(const real Rt[9], const real p[3], real w[3])
{
    w[0] = Rt[0]*p[0] + Rt[3]*p[1] + Rt[6]*p[2];
    w[1] = Rt[1]*p[0] + Rt[4]*p[1] + Rt[7]*p[2];
    w[2] = Rt[2]*p[0] + Rt[5]*p[1] + Rt[8]*p[2];
}

/// Local edge vectors AB, AC, AD of the element, rotated in its frame.
template<class real, int BS>
ZENER_HD void zenerLocalEdges(const ZenerGPUElement<real,BS>* e, int tid, const real Rt[9],
                              const real* v, int stride, real lB[3], real lC[3], real lD[3])
{
    const real* A = v + e->ia[tid]*stride;
    const real* B = v + e->ib[tid]*stride;
    const real* C = v + e->ic[tid]*stride;
    const real* D = v + e->id[tid]*stride;
    real t[3];
    for (int k = 0; k < 3; ++k) t[k] = B[k] - A[k];
    zenerToLocal(Rt, t, lB);
    for (int k = 0; k < 3; ++k) t[k] = C[k] - A[k];
    zenerToLocal(Rt, t, lC);
    for (int k = 0; k < 3; ++k) t[k] = D[k] - A[k];
    zenerToLocal(Rt, t, lD);
}

/// SofaCUDA convention: node force = - eforce, with eforce_A = -(fB+fC+fD).
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template<class real, int BS, class Add>
ZENER_HD void zenerScatter(const ZenerGPUElement<real,BS>* e, int tid, real* f, int stride, const real Rt[9],
                           const real lB[3], const real lC[3], const real lD[3], const Add& add)
{
    real wB[3], wC[3], wD[3];
    zenerToWorld(Rt, lB, wB);
    zenerToWorld(Rt, lC, wC);
    zenerToWorld(Rt, lD, wD);
    const int ia = e->ia[tid], ib = e->ib[tid], ic = e->ic[tid], id = e->id[tid];
    for (int k = 0; k < 3; ++k)
    {
        add(f + ia*stride + k, wB[k] + wC[k] + wD[k]);
        add(f + ib*stride + k, -wB[k]);
        add(f + ic*stride + k, -wC[k]);
        add(f + id*stride + k, -wD[k]);
    }
}

/// addForce body for element (block, tid): advances the history if dtUpdate > 0,
/// then adds the Zener correction of the internal force at x.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template<class real, int BS, class Add>
ZENER_HD void zenerElementAddForce(int block, int tid, const ZenerGPUElement<real,BS>* elems,
                                   const real* rotations, const real* params, real* history,
                                   real* f, const real* x, int stride, real dt, real dtUpdate,
                                   const Add& add)
{
    const ZenerGPUElement<real,BS>* e = elems + block;
    const real* P = params + block * ZENER_NPARAM * BS + tid;
    const real r = P[0];
    const real invTauM = P[BS];
    const real invTauF = P[2*BS];
    if (r == real(0) && invTauF == real(0)) return; // purely elastic element

    real Rt[9];
    const real* R = rotations + block * 9 * BS + tid;
    for (int k = 0; k < 9; ++k) Rt[k] = R[k*BS];

    real uB[3], uC[3], uD[3];
    zenerLocalEdges(e, tid, Rt, x, stride, uB, uC, uD);
    const real cy = e->cy[tid], dy = e->dy[tid], dz = e->dz[tid];
    uB[0] -= e->bx[tid];
    uC[0] -= e->cx[tid]; uC[1] -= cy;
    uD[0] -= e->dx[tid]; uD[1] -= dy; uD[2] -= dz;

    const real Jbx = e->Jbx_bx[tid], Jby = e->Jby_bx[tid], Jbz = e->Jbz_bx[tid];
    real eps[6];
    zenerStrain(Jbx, Jby, Jbz, cy, dy, dz, uB, uC, uD, eps);

    real* H = history + block * ZENER_NHIST * BS + tid;
    real ev[6], ef[6];
    for (int k = 0; k < 6; ++k) { ev[k] = H[k*BS]; ef[k] = H[(6+k)*BS]; }
    if (dtUpdate > real(0))
    {
        // close the previous step: x is now the end of step state
        zenerUpdateHistory(r, dtUpdate*invTauM, dtUpdate*invTauF, eps, ev, ef);
        for (int k = 0; k < 6; ++k) { H[k*BS] = ev[k]; H[(6+k)*BS] = ef[k]; }
    }

    real S[6];
    zenerExtraStress(e->mu2_bx2[tid], r, zenerGamma(dt, invTauM), eps, ev, ef, S);

    real lB[3], lC[3], lD[3];
    zenerNodalForces(Jbx, Jby, Jbz, cy, dy, dz, S, lB, lC, lD);
    zenerScatter(e, tid, f, stride, Rt, lB, lC, lD, add);
}

/// addDForce body: df += factor * (dF_extra/dx) dx, rotations of the last addForce.
#if defined(__CUDACC__)
#pragma nv_exec_check_disable
#endif
template<class real, int BS, class Add>
ZENER_HD void zenerElementAddDForce(int block, int tid, const ZenerGPUElement<real,BS>* elems,
                                    const real* rotations, const real* params,
                                    real* df, const real* dx, int stride, real dt, real factor,
                                    const Add& add)
{
    const ZenerGPUElement<real,BS>* e = elems + block;
    const real* P = params + block * ZENER_NPARAM * BS + tid;
    const real r = P[0];
    if (r == real(0)) return; // the flow is frozen within a step: no tangent contribution
    const real invTauM = P[BS];

    real Rt[9];
    const real* R = rotations + block * 9 * BS + tid;
    for (int k = 0; k < 9; ++k) Rt[k] = R[k*BS];

    real uB[3], uC[3], uD[3];
    zenerLocalEdges(e, tid, Rt, dx, stride, uB, uC, uD);

    const real cy = e->cy[tid], dy = e->dy[tid], dz = e->dz[tid];
    const real Jbx = e->Jbx_bx[tid], Jby = e->Jby_bx[tid], Jbz = e->Jbz_bx[tid];
    real de[6];
    zenerStrain(Jbx, Jby, Jbz, cy, dy, dz, uB, uC, uD, de);

    real dS[6];
    zenerExtraDStress(e->mu2_bx2[tid] * factor, r, zenerGamma(dt, invTauM), de, dS);

    real lB[3], lC[3], lD[3];
    zenerNodalForces(Jbx, Jby, Jbz, cy, dy, dz, dS, lB, lC, lD);
    zenerScatter(e, tid, df, stride, Rt, lB, lC, lD, add);
}

} // namespace sofacudazener
