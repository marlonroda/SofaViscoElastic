/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION (ZenerTetrahedronFEM)   *
*  LGPL 2.1.                                                                   *
*******************************************************************************
*  Per element math, shared by the CUDA kernels and by the CPU reference used  *
*  in the tests, so that the tested code is the code that runs on the GPU.     *
*                                                                             *
*  Frame and units follow SofaCUDA (LARGE corotational method):               *
*    local rest positions  a = 0, b = (bx,0,0), c = (cx,cy,0), d = (dx,dy,dz) *
*    "scaled" strain       e = (cy*dz) * eps  = J^T u / bx                    *
*    stored stiffness      gamma = lambda*bx^2/(36V), mu2 = 2*mu*bx^2/(36V)   *
*    Voigt order           xx, yy, zz, xy, yz, zx (engineering shears)        *
*                                                                             *
*  Constitutive law (deviatoric part only, the volumetric part stays elastic):*
*    s = 2 mu_inf (e - e_f) + 2 mu_M (e - e_f - e_v)                          *
*    de_v/dt = (e - e_f - e_v) / tau_M          (Maxwell arm)                 *
*    de_f/dt = s / (2 eta_f),  eta_f = mu_inf * tau_F   (flow dashpot)        *
*  with mu_M = r * mu_inf, r = E_M / E_inf (same Poisson ratio).             *
*  e_v and e_f are trace free; they are stored in the corotated frame.        *
******************************************************************************/
#pragma once

#if defined(__CUDACC__)
#  define ZENER_HD __host__ __device__ __forceinline__
#else
#  define ZENER_HD inline
#endif

namespace sofacudazener
{

/// e = M u, with u the local displacements of B, C, D (A is the frame origin).
/// Same algebra as TetrahedronFEMForceFieldCuda3t_calcDForce_kernel in SofaCUDA.
template<class real>
ZENER_HD void zenerStrain(const real Jbx, const real Jby, const real Jbz,
                          const real cy, const real dy, const real dz,
                          const real uB[3], const real uC[3], const real uD[3],
                          real e[6])
{
    e[0] = Jbx*uB[0];
    e[1] = Jby*uB[1] + dz*uC[1];
    e[2] = Jbz*uB[2] - dy*uC[2] + cy*uD[2];
    e[3] = Jby*uB[0] + Jbx*uB[1] + dz*uC[0];
    e[4] = Jbz*uB[1] + Jby*uB[2] - dy*uC[1] + dz*uC[2] + cy*uD[1];
    e[5] = Jbz*uB[0] + Jbx*uB[2] - dy*uC[0] + cy*uD[0];
}

/// fB, fC, fD = M^T S in the local frame. SofaCUDA convention: these are the
/// element "eforce" values, the node forces are f_B = -fB, ..., f_A = fB+fC+fD.
template<class real>
ZENER_HD void zenerNodalForces(const real Jbx, const real Jby, const real Jbz,
                               const real cy, const real dy, const real dz,
                               const real S[6], real fB[3], real fC[3], real fD[3])
{
    fD[0] = cy*S[5];
    fD[1] = cy*S[4];
    fD[2] = cy*S[2];
    fC[0] = dz*S[3] - dy*S[5];
    fC[1] = dz*S[1] - dy*S[4];
    fC[2] = dz*S[4] - dy*S[2];
    fB[0] = Jbx*S[0] + Jby*S[3] + Jbz*S[5];
    fB[1] = Jby*S[1] + Jbx*S[3] + Jbz*S[4];
    fB[2] = Jbz*S[2] + Jby*S[4] + Jbx*S[5];
}

/// Elastic stress computed by SofaCUDA (S = K e). Only used by the CPU reference.
template<class real>
ZENER_HD void zenerElasticStress(const real gamma, const real mu2, const real e[6], real S[6])
{
    const real tr = e[0] + e[1] + e[2];
    S[0] = mu2*e[0] + gamma*tr;
    S[1] = mu2*e[1] + gamma*tr;
    S[2] = mu2*e[2] + gamma*tr;
    S[3] = real(0.5)*mu2*e[3];
    S[4] = real(0.5)*mu2*e[4];
    S[5] = real(0.5)*mu2*e[5];
}

/// Algorithmic factor of the Maxwell arm for a backward Euler step of length dt:
/// g = tau_M / (tau_M + dt) = 1 / (1 + dt/tau_M).
template<class real>
ZENER_HD real zenerGamma(const real dt, const real invTauM)
{
    return real(1) / (real(1) + dt*invTauM);
}

/// Stress added on top of the elastic one, with the history frozen during the step:
///   S_extra = -C_inf e_f + g C_M (dev(e) - e_f - e_v)
/// (C_inf e_f = 2 mu_inf e_f because e_f is trace free.)
template<class real>
ZENER_HD void zenerExtraStress(const real mu2, const real r, const real g,
                               const real e[6], const real ev[6], const real ef[6],
                               real S[6])
{
    const real tr3 = (e[0] + e[1] + e[2]) * real(1.0/3.0);
    const real gr = g*r;
    for (int i = 0; i < 3; ++i)
        S[i] = mu2 * (gr*(e[i] - tr3 - ef[i] - ev[i]) - ef[i]);
    for (int i = 3; i < 6; ++i)
        S[i] = real(0.5)*mu2 * (gr*(e[i] - ef[i] - ev[i]) - ef[i]);
}

/// Tangent of the extra stress (consistent with zenerExtraStress for frozen history).
template<class real>
ZENER_HD void zenerExtraDStress(const real mu2, const real r, const real g,
                                const real de[6], real dS[6])
{
    const real tr3 = (de[0] + de[1] + de[2]) * real(1.0/3.0);
    const real k = g*r*mu2;
    dS[0] = k*(de[0] - tr3);
    dS[1] = k*(de[1] - tr3);
    dS[2] = k*(de[2] - tr3);
    dS[3] = real(0.5)*k*de[3];
    dS[4] = real(0.5)*k*de[4];
    dS[5] = real(0.5)*k*de[5];
}

/// Coupled backward Euler update of (e_v, e_f) over a step, given the strain at
/// the end of the step. a = dt/tau_M, b = dt/tau_F. Per component d = dev(e):
///   (1+a) v + a f           = v0 + a d
///   b r v + (1 + b(1+r)) f  = f0 + b(1+r) d
/// Unconditionally stable, keeps e_v and e_f trace free.
template<class real>
ZENER_HD void zenerUpdateHistory(const real r, const real a, const real b,
                                 const real e[6], real ev[6], real ef[6])
{
    const real tr3 = (e[0] + e[1] + e[2]) * real(1.0/3.0);
    const real b1 = b*(real(1) + r);
    const real det = (real(1) + a)*(real(1) + b1) - a*b*r;
    const real inv = real(1) / det;
    for (int i = 0; i < 6; ++i)
    {
        const real d = (i < 3) ? e[i] - tr3 : e[i];
        const real p = ev[i] + a*d;
        const real q = ef[i] + b1*d;
        ev[i] = ((real(1) + b1)*p - a*q) * inv;
        ef[i] = ((real(1) + a)*q - b*r*p) * inv;
    }
}

} // namespace sofacudazener
