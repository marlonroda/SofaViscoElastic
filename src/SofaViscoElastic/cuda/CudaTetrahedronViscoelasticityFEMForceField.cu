/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA DEVICE KERNELS                         *
******************************************************************************/
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define BSIZE 128

// Device helper: float3 addition
__device__ __forceinline__ float3 operator+(const float3& a, const float3& b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

// Device helper: float3 scalar multiply
__device__ __forceinline__ float3 operator*(const float3& a, float s)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

// Device helper: float3 dot product
__device__ __forceinline__ float dot3(const float3& a, const float3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

// ----------------------------------------------------------------------------
// KERNEL: addForce
// ----------------------------------------------------------------------------
__global__ void visco_addForce_kernel(
    unsigned int nbTets,
    const float3* __restrict__ x,
    float3* __restrict__ f,
    const int4* __restrict__ elems,
    const float* __restrict__ shapeInfo,
    const float* __restrict__ viscoPrev,
    float* __restrict__ viscoHistory,
    float* __restrict__ currentF,
    float* __restrict__ currentS,
    float dt,
    float G0,
    float G1,
    float tau,
    float lambda
)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbTets) return;

    int4 tet = elems[idx];
    float3 p0 = x[tet.x];
    float3 p1 = x[tet.y];
    float3 p2 = x[tet.z];
    float3 p3 = x[tet.w];

    float3 dp1 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    float3 dp2 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    float3 dp3 = make_float3(p3.x - p0.x, p3.y - p0.y, p3.z - p0.z);

    int s_off = idx * 10;
    float3 b1 = make_float3(shapeInfo[s_off + 0], shapeInfo[s_off + 1], shapeInfo[s_off + 2]);
    float3 b2 = make_float3(shapeInfo[s_off + 3], shapeInfo[s_off + 4], shapeInfo[s_off + 5]);
    float3 b3 = make_float3(shapeInfo[s_off + 6], shapeInfo[s_off + 7], shapeInfo[s_off + 8]);
    float V0  = shapeInfo[s_off + 9];

    // Deformation gradient F = sum(dp_j (x) b_j)
    float F00 = dp1.x * b1.x + dp2.x * b2.x + dp3.x * b3.x;
    float F01 = dp1.x * b1.y + dp2.x * b2.y + dp3.x * b3.y;
    float F02 = dp1.x * b1.z + dp2.x * b2.z + dp3.x * b3.z;

    float F10 = dp1.y * b1.x + dp2.y * b2.x + dp3.y * b3.x;
    float F11 = dp1.y * b1.y + dp2.y * b2.y + dp3.y * b3.y;
    float F12 = dp1.y * b1.z + dp2.y * b2.z + dp3.y * b3.z;

    float F20 = dp1.z * b1.x + dp2.z * b2.x + dp3.z * b3.x;
    float F21 = dp1.z * b1.y + dp2.z * b2.y + dp3.z * b3.y;
    float F22 = dp1.z * b1.z + dp2.z * b2.z + dp3.z * b3.z;

    // Cache F for addDForce
    int f_off = idx * 9;
    currentF[f_off + 0] = F00; currentF[f_off + 1] = F01; currentF[f_off + 2] = F02;
    currentF[f_off + 3] = F10; currentF[f_off + 4] = F11; currentF[f_off + 5] = F12;
    currentF[f_off + 6] = F20; currentF[f_off + 7] = F21; currentF[f_off + 8] = F22;

    // Right Cauchy-Green deformation tensor C = F^T * F
    float C00 = F00*F00 + F10*F10 + F20*F20;
    float C11 = F01*F01 + F11*F11 + F21*F21;
    float C22 = F02*F02 + F12*F12 + F22*F22;

    float C01 = F00*F01 + F10*F11 + F20*F21;
    float C02 = F00*F02 + F10*F12 + F20*F22;
    float C12 = F01*F02 + F11*F12 + F21*F22;

    // Green-Lagrange strain tensor E = 0.5 * (C - I)
    float E00 = 0.5f * (C00 - 1.0f);
    float E11 = 0.5f * (C11 - 1.0f);
    float E22 = 0.5f * (C22 - 1.0f);
    float E01 = 0.5f * C01;
    float E02 = 0.5f * C02;
    float E12 = 0.5f * C12;

    float trE = E00 + E11 + E22;

    // SLS Maxwell First Order relaxation history update:
    // Evisc = (1 / (1 + tau/dt)) * ( (tau/dt) * Evisc_prev + E )
    // Evisc_prev is the value committed at the end of the previous time step (viscoPrev);
    // the trial value is written to viscoHistory and committed by the host on AnimateEndEvent,
    // so several addForce calls within one step do not advance the history several times.
    int h_off = idx * 6;
    float ratio = (dt > 1e-8f) ? (tau / dt) : 100.0f;
    float beta  = 1.0f / (1.0f + ratio);
    float alpha = ratio * beta;

    float Evisc00 = alpha * viscoPrev[h_off + 0] + beta * E00;
    float Evisc11 = alpha * viscoPrev[h_off + 1] + beta * E11;
    float Evisc22 = alpha * viscoPrev[h_off + 2] + beta * E22;
    float Evisc01 = alpha * viscoPrev[h_off + 3] + beta * E01;
    float Evisc02 = alpha * viscoPrev[h_off + 4] + beta * E02;
    float Evisc12 = alpha * viscoPrev[h_off + 5] + beta * E12;

    viscoHistory[h_off + 0] = Evisc00;
    viscoHistory[h_off + 1] = Evisc11;
    viscoHistory[h_off + 2] = Evisc22;
    viscoHistory[h_off + 3] = Evisc01;
    viscoHistory[h_off + 4] = Evisc02;
    viscoHistory[h_off + 5] = Evisc12;

    // Second Piola-Kirchhoff stress: S = 2*G0*E + 2*G1*(E - Evisc) + lambda*trE*I
    float Ediff00 = E00 - Evisc00;
    float Ediff11 = E11 - Evisc11;
    float Ediff22 = E22 - Evisc22;
    float Ediff01 = E01 - Evisc01;
    float Ediff02 = E02 - Evisc02;
    float Ediff12 = E12 - Evisc12;

    float S00 = 2.0f * G0 * E00 + 2.0f * G1 * Ediff00 + lambda * trE;
    float S11 = 2.0f * G0 * E11 + 2.0f * G1 * Ediff11 + lambda * trE;
    float S22 = 2.0f * G0 * E22 + 2.0f * G1 * Ediff22 + lambda * trE;
    float S01 = 2.0f * G0 * E01 + 2.0f * G1 * Ediff01;
    float S02 = 2.0f * G0 * E02 + 2.0f * G1 * Ediff02;
    float S12 = 2.0f * G0 * E12 + 2.0f * G1 * Ediff12;

    // Cache S for addDForce
    currentS[h_off + 0] = S00; currentS[h_off + 1] = S11; currentS[h_off + 2] = S22;
    currentS[h_off + 3] = S01; currentS[h_off + 4] = S02; currentS[h_off + 5] = S12;

    // First Piola-Kirchhoff stress P = F * S
    float P00 = F00*S00 + F01*S01 + F02*S02;
    float P01 = F00*S01 + F01*S11 + F02*S12;
    float P02 = F00*S02 + F01*S12 + F02*S22;

    float P10 = F10*S00 + F11*S01 + F12*S02;
    float P11 = F10*S01 + F11*S11 + F12*S12;
    float P12 = F10*S02 + F11*S12 + F12*S22;

    float P20 = F20*S00 + F21*S01 + F22*S02;
    float P21 = F20*S01 + F21*S11 + F22*S12;
    float P22 = F20*S02 + F21*S12 + F22*S22;

    // Nodal forces: f_j = - V0 * (P * b_j)
    float3 f1 = make_float3(
        -V0 * (P00*b1.x + P01*b1.y + P02*b1.z),
        -V0 * (P10*b1.x + P11*b1.y + P12*b1.z),
        -V0 * (P20*b1.x + P21*b1.y + P22*b1.z)
    );
    float3 f2 = make_float3(
        -V0 * (P00*b2.x + P01*b2.y + P02*b2.z),
        -V0 * (P10*b2.x + P11*b2.y + P12*b2.z),
        -V0 * (P20*b2.x + P21*b2.y + P22*b2.z)
    );
    float3 f3 = make_float3(
        -V0 * (P00*b3.x + P01*b3.y + P02*b3.z),
        -V0 * (P10*b3.x + P11*b3.y + P12*b3.z),
        -V0 * (P20*b3.x + P21*b3.y + P22*b3.z)
    );
    float3 f0 = make_float3(
        -(f1.x + f2.x + f3.x),
        -(f1.y + f2.y + f3.y),
        -(f1.z + f2.z + f3.z)
    );

    // Atomic scatter into nodal force vector f
    atomicAdd(&(f[tet.x].x), f0.x);
    atomicAdd(&(f[tet.x].y), f0.y);
    atomicAdd(&(f[tet.x].z), f0.z);

    atomicAdd(&(f[tet.y].x), f1.x);
    atomicAdd(&(f[tet.y].y), f1.y);
    atomicAdd(&(f[tet.y].z), f1.z);

    atomicAdd(&(f[tet.z].x), f2.x);
    atomicAdd(&(f[tet.z].y), f2.y);
    atomicAdd(&(f[tet.z].z), f2.z);

    atomicAdd(&(f[tet.w].x), f3.x);
    atomicAdd(&(f[tet.w].y), f3.y);
    atomicAdd(&(f[tet.w].z), f3.z);
}

// ----------------------------------------------------------------------------
// KERNEL: addDForce
// ----------------------------------------------------------------------------
__global__ void visco_addDForce_kernel(
    unsigned int nbTets,
    const float3* __restrict__ dx,
    float3* __restrict__ df,
    const int4* __restrict__ elems,
    const float* __restrict__ shapeInfo,
    const float* __restrict__ currentF,
    const float* __restrict__ currentS,
    float kFactor,
    float G0,
    float lambda
)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nbTets) return;

    int4 tet = elems[idx];
    float3 dx0 = dx[tet.x];
    float3 dx1 = dx[tet.y];
    float3 dx2 = dx[tet.z];
    float3 dx3 = dx[tet.w];

    float3 d_dp1 = make_float3(dx1.x - dx0.x, dx1.y - dx0.y, dx1.z - dx0.z);
    float3 d_dp2 = make_float3(dx2.x - dx0.x, dx2.y - dx0.y, dx2.z - dx0.z);
    float3 d_dp3 = make_float3(dx3.x - dx0.x, dx3.y - dx0.y, dx3.z - dx0.z);

    int s_off = idx * 10;
    float3 b1 = make_float3(shapeInfo[s_off + 0], shapeInfo[s_off + 1], shapeInfo[s_off + 2]);
    float3 b2 = make_float3(shapeInfo[s_off + 3], shapeInfo[s_off + 4], shapeInfo[s_off + 5]);
    float3 b3 = make_float3(shapeInfo[s_off + 6], shapeInfo[s_off + 7], shapeInfo[s_off + 8]);
    float V0  = shapeInfo[s_off + 9];

    int f_off = idx * 9;
    float F00 = currentF[f_off + 0], F01 = currentF[f_off + 1], F02 = currentF[f_off + 2];
    float F10 = currentF[f_off + 3], F11 = currentF[f_off + 4], F12 = currentF[f_off + 5];
    float F20 = currentF[f_off + 6], F21 = currentF[f_off + 7], F22 = currentF[f_off + 8];

    int h_off = idx * 6;
    float S00 = currentS[h_off + 0], S11 = currentS[h_off + 1], S22 = currentS[h_off + 2];
    float S01 = currentS[h_off + 3], S02 = currentS[h_off + 4], S12 = currentS[h_off + 5];

    // dF = sum(d_dp_j (x) b_j)
    float dF00 = d_dp1.x * b1.x + d_dp2.x * b2.x + d_dp3.x * b3.x;
    float dF01 = d_dp1.x * b1.y + d_dp2.x * b2.y + d_dp3.x * b3.y;
    float dF02 = d_dp1.x * b1.z + d_dp2.x * b2.z + d_dp3.x * b3.z;

    float dF10 = d_dp1.y * b1.x + d_dp2.y * b2.x + d_dp3.y * b3.x;
    float dF11 = d_dp1.y * b1.y + d_dp2.y * b2.y + d_dp3.y * b3.y;
    float dF12 = d_dp1.y * b1.z + d_dp2.y * b2.z + d_dp3.y * b3.z;

    float dF20 = d_dp1.z * b1.x + d_dp2.z * b2.x + d_dp3.z * b3.x;
    float dF21 = d_dp1.z * b1.y + d_dp2.z * b2.y + d_dp3.z * b3.y;
    float dF22 = d_dp1.z * b1.z + d_dp2.z * b2.z + d_dp3.z * b3.z;

    // dE = 0.5 * (dF^T * F + F^T * dF)
    float dE00 = dF00*F00 + dF10*F10 + dF20*F20;
    float dE11 = dF01*F01 + dF11*F11 + dF21*F21;
    float dE22 = dF02*F02 + dF12*F12 + dF22*F22;
    float dE01 = 0.5f * (dF00*F01 + dF10*F11 + dF20*F21 + F00*dF01 + F10*dF11 + F20*dF21);
    float dE02 = 0.5f * (dF00*F02 + dF10*F12 + dF20*F22 + F00*dF02 + F10*dF12 + F20*dF22);
    float dE12 = 0.5f * (dF01*F02 + dF11*F12 + dF21*F22 + F01*dF02 + F11*dF12 + F21*dF22);

    float trdE = dE00 + dE11 + dE22;

    // Long-term tangent elasticity: dS = 2*G0*dE + lambda*trdE*I
    float dS00 = 2.0f * G0 * dE00 + lambda * trdE;
    float dS11 = 2.0f * G0 * dE11 + lambda * trdE;
    float dS22 = 2.0f * G0 * dE22 + lambda * trdE;
    float dS01 = 2.0f * G0 * dE01;
    float dS02 = 2.0f * G0 * dE02;
    float dS12 = 2.0f * G0 * dE12;

    // dP = dF * S + F * dS
    float dP00 = dF00*S00 + dF01*S01 + dF02*S02 + F00*dS00 + F01*dS01 + F02*dS02;
    float dP01 = dF00*S01 + dF01*S11 + dF02*S12 + F00*dS01 + F01*dS11 + F02*dS12;
    float dP02 = dF00*S02 + dF01*S12 + dF02*S22 + F00*dS02 + F01*dS12 + F02*dS22;

    float dP10 = dF10*S00 + dF11*S01 + dF12*S02 + F10*dS00 + F11*dS01 + F12*dS02;
    float dP11 = dF10*S01 + dF11*S11 + dF12*S12 + F10*dS01 + F11*dS11 + F12*dS12;
    float dP12 = dF10*S02 + dF11*S12 + dF12*S22 + F10*dS02 + F11*dS12 + F12*dS22;

    float dP20 = dF20*S00 + dF21*S01 + dF22*S02 + F20*dS00 + F21*dS01 + F22*dS02;
    float dP21 = dF20*S01 + dF21*S11 + dF22*S12 + F20*dS01 + F21*dS11 + F22*dS12;
    float dP22 = dF20*S02 + dF21*S12 + dF22*S22 + F20*dS02 + F21*dS12 + F22*dS22;

    float scale = -V0 * kFactor;
    float3 df1 = make_float3(
        scale * (dP00*b1.x + dP01*b1.y + dP02*b1.z),
        scale * (dP10*b1.x + dP11*b1.y + dP12*b1.z),
        scale * (dP20*b1.x + dP21*b1.y + dP22*b1.z)
    );
    float3 df2 = make_float3(
        scale * (dP00*b2.x + dP01*b2.y + dP02*b2.z),
        scale * (dP10*b2.x + dP11*b2.y + dP12*b2.z),
        scale * (dP20*b2.x + dP21*b2.y + dP22*b2.z)
    );
    float3 df3 = make_float3(
        scale * (dP00*b3.x + dP01*b3.y + dP02*b3.z),
        scale * (dP10*b3.x + dP11*b3.y + dP12*b3.z),
        scale * (dP20*b3.x + dP21*b3.y + dP22*b3.z)
    );
    float3 df0 = make_float3(
        -(df1.x + df2.x + df3.x),
        -(df1.y + df2.y + df3.y),
        -(df1.z + df2.z + df3.z)
    );

    atomicAdd(&(df[tet.x].x), df0.x);
    atomicAdd(&(df[tet.x].y), df0.y);
    atomicAdd(&(df[tet.x].z), df0.z);

    atomicAdd(&(df[tet.y].x), df1.x);
    atomicAdd(&(df[tet.y].y), df1.y);
    atomicAdd(&(df[tet.y].z), df1.z);

    atomicAdd(&(df[tet.z].x), df2.x);
    atomicAdd(&(df[tet.z].y), df2.y);
    atomicAdd(&(df[tet.z].z), df2.z);

    atomicAdd(&(df[tet.w].x), df3.x);
    atomicAdd(&(df[tet.w].y), df3.y);
    atomicAdd(&(df[tet.w].z), df3.z);
}

// ----------------------------------------------------------------------------
// HOST C WRAPPERS
// ----------------------------------------------------------------------------
extern "C"
{

void ViscoelasticFEMForceFieldCuda3f_addForce(
    unsigned int nbTets,
    unsigned int nbVertices,
    const void* x,
    void* f,
    const void* elems,
    const void* shapeInfo,
    const void* viscoPrev,
    void* viscoHistory,
    void* currentF,
    void* currentS,
    float dt,
    float G0,
    float G1,
    float tau,
    float lambda
)
{
    if (nbTets == 0) return;
    dim3 threads(BSIZE, 1);
    dim3 grid((nbTets + BSIZE - 1) / BSIZE, 1);

    visco_addForce_kernel<<<grid, threads>>>(
        nbTets,
        (const float3*)x,
        (float3*)f,
        (const int4*)elems,
        (const float*)shapeInfo,
        (const float*)viscoPrev,
        (float*)viscoHistory,
        (float*)currentF,
        (float*)currentS,
        dt, G0, G1, tau, lambda
    );
}

void ViscoelasticFEMForceFieldCuda3f_addDForce(
    unsigned int nbTets,
    unsigned int nbVertices,
    const void* dx,
    void* df,
    const void* elems,
    const void* shapeInfo,
    const void* currentF,
    const void* currentS,
    float kFactor,
    float G0,
    float lambda
)
{
    if (nbTets == 0) return;
    dim3 threads(BSIZE, 1);
    dim3 grid((nbTets + BSIZE - 1) / BSIZE, 1);

    visco_addDForce_kernel<<<grid, threads>>>(
        nbTets,
        (const float3*)dx,
        (float3*)df,
        (const int4*)elems,
        (const float*)shapeInfo,
        (const float*)currentF,
        (const float*)currentS,
        kFactor, G0, lambda
    );
}

} // extern "C"
