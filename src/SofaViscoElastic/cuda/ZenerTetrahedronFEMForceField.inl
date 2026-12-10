/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  ZenerTetrahedronFEMForceField: modified Zener (Maxwell arm + flow dashpot)  *
*  on top of SofaCUDA's corotational CudaTetrahedronFEMForceField.             *
*  LGPL 2.1.                                                                   *
******************************************************************************/
#pragma once

#include <SofaViscoElastic/cuda/ZenerTetrahedronFEMForceField.h>
#include <SofaViscoElastic/cuda/ZenerKernelBody.h>
#include <SofaCUDA/component/solidmechanics/fem/elastic/CudaTetrahedronFEMForceField.inl>
#include <sofa/simulation/AnimateEndEvent.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/helper/accessor.h>
#include <algorithm>
#include <cstring>

namespace sofa::gpu::cuda
{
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
} // namespace sofa::gpu::cuda

namespace sofa::SofaViscoElastic
{

namespace detail
{
using sofacudazener::ZenerGPUElement;
using sofacudazener::ZENER_NPARAM;
using sofacudazener::ZENER_NHIST;

template<class Real> struct ZenerKernels;

template<> struct ZenerKernels<float>
{
    static void addForce(unsigned int n, const void* e, const void* R, const void* p, void* h,
                         void* f, const void* x, int stride, double dt, double dtUpd)
    { sofa::gpu::cuda::ZenerTetraFEMCuda3f_addForce(n, e, R, p, h, f, x, stride, dt, dtUpd); }
    static void addDForce(unsigned int n, const void* e, const void* R, const void* p,
                          void* df, const void* dx, int stride, double dt, double k)
    { sofa::gpu::cuda::ZenerTetraFEMCuda3f_addDForce(n, e, R, p, df, dx, stride, dt, k); }
};

#ifdef SOFA_GPU_CUDA_DOUBLE
template<> struct ZenerKernels<double>
{
    static void addForce(unsigned int n, const void* e, const void* R, const void* p, void* h,
                         void* f, const void* x, int stride, double dt, double dtUpd)
    { sofa::gpu::cuda::ZenerTetraFEMCuda3d_addForce(n, e, R, p, h, f, x, stride, dt, dtUpd); }
    static void addDForce(unsigned int n, const void* e, const void* R, const void* p,
                          void* df, const void* dx, int stride, double dt, double k)
    { sofa::gpu::cuda::ZenerTetraFEMCuda3d_addDForce(n, e, R, p, df, dx, stride, dt, k); }
};
#endif

enum { NPARAM = ZENER_NPARAM, NHIST = ZENER_NHIST };
} // namespace detail

template<class DataTypes>
ZenerTetrahedronFEMForceField<DataTypes>::ZenerTetrahedronFEMForceField()
    : d_youngModulusMaxwell(initData(&d_youngModulusMaxwell, { Real(0) }, "youngModulusMaxwell",
                                     "Young modulus E_M of the Maxwell arm, same unit as youngModulus (0 = no Maxwell arm). One value, or one per tetrahedron"))
    , d_tauMaxwell(initData(&d_tauMaxwell, { Real(1) }, "tauMaxwell",
                            "Relaxation time tau_M of the Maxwell arm (scene time unit). One value, or one per tetrahedron"))
    , d_tauFlow(initData(&d_tauFlow, { Real(0) }, "tauFlow",
                         "Flow time tau_F = eta_f/mu_inf of the series dashpot (scene time unit, 0 = no flow, permanent set otherwise). One value, or one per tetrahedron"))
    , d_freezeHistory(initData(&d_freezeHistory, false, "freezeHistory",
                               "Do not advance the internal variables (debug)"))
{
    this->f_listening.setValue(true);

    static_assert(sizeof(typename InternalData::GPUElement) == sizeof(detail::ZenerGPUElement<Real, BSIZE>),
                  "SofaCUDA GPUElement layout changed: update ZenerGPUElement in ZenerKernelBody.h");
}

template<class DataTypes>
auto ZenerTetrahedronFEMForceField<DataTypes>::valueInElement(const VecReal& v, sofa::Index i, Real def) const -> Real
{
    if (v.size() > i) return v[i];
    if (!v.empty()) return v[0];
    return def;
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::init()
{
    Inherit::init(); // calls reinit()
    if (this->method != Inherit::LARGE)
        msg_warning() << "The CUDA tetrahedral FEM only implements method=\"large\"";
    syncParameters(true);
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::reinit()
{
    Inherit::reinit();
    syncParameters(true);
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::reset()
{
    Inherit::reset();
    clearHistory();
    m_pendingUpdate = false;
    m_pendingDt = 0;
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::clearHistory()
{
    if (m_history.empty()) return;
    Real* h = m_history.hostWrite();
    std::fill(h, h + m_history.size(), Real(0));
}

/// Rebuild the per element GPU parameters when a Data or the mesh changed.
/// Returns true if the component has a viscous part.
template<class DataTypes>
bool ZenerTetrahedronFEMForceField<DataTypes>::syncParameters(bool force)
{
    const int n = this->data.size();
    const int counters[6] = {
        d_youngModulusMaxwell.getCounter(), d_tauMaxwell.getCounter(), d_tauFlow.getCounter(),
        this->d_youngModulus.getCounter(), this->d_localStiffnessFactor.getCounter(),
        static_cast<int>(this->materialsStiffnesses.size()) };

    if (!force && n == m_nbElem && std::equal(counters, counters + 6, m_counters))
        return m_active;
    std::copy(counters, counters + 6, m_counters);

    const int nbBlocks = (n + BSIZE - 1) / BSIZE;
    if (n != m_nbElem)
    {
        m_history.resize(std::size_t(nbBlocks) * detail::NHIST * BSIZE);
        clearHistory();
        m_pendingUpdate = false;
        m_pendingDt = 0;
    }
    m_nbElem = n;

    m_params.resize(std::size_t(nbBlocks) * detail::NPARAM * BSIZE);
    Real* p = m_params.hostWrite();
    std::fill(p, p + m_params.size(), Real(0));
    m_hostR.assign(n, Real(0));
    m_hostInvTauM.assign(n, Real(0));

    const VecReal& EM = d_youngModulusMaxwell.getValue();
    const VecReal& tauM = d_tauMaxwell.getValue();
    const VecReal& tauF = d_tauFlow.getValue();
    const VecReal& lsf = this->d_localStiffnessFactor.getValue();

    m_active = false;
    bool warned = false;
    for (int i = 0; i < n; ++i)
    {
        const Real factor = lsf.empty() ? Real(1) : lsf[std::size_t(i) * lsf.size() / n];
        const Real Einf = factor * this->getYoungModulusInElement(i);
        const Real Em = valueInElement(EM, i, Real(0));
        const Real tm = valueInElement(tauM, i, Real(1));
        const Real tf = valueInElement(tauF, i, Real(0));

        Real r = 0, itm = 0, itf = 0;
        if (Em > 0 && Einf > 0)
        {
            if (tm > 0) { r = Em / Einf; itm = Real(1) / tm; }
            else if (!warned) { msg_warning() << "tauMaxwell <= 0: Maxwell arm ignored"; warned = true; }
        }
        if (tf > 0) itf = Real(1) / tf;

        const int blk = i / BSIZE, t = i % BSIZE;
        Real* pb = p + std::size_t(blk) * detail::NPARAM * BSIZE + t;
        pb[0] = r;
        pb[BSIZE] = itm;
        pb[2*BSIZE] = itf;
        m_hostR[i] = r;
        m_hostInvTauM[i] = itm;
        m_active = m_active || r > 0 || itf > 0;
    }

    msg_info() << n << " tetrahedra, viscous part " << (m_active ? "active" : "inactive");
    return m_active;
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_f,
                                                        const DataVecCoord& d_x, const DataVecDeriv& d_v)
{
    // elastic part, also refreshes the per element rotations in data.state
    Inherit::addForce(mparams, d_f, d_x, d_v);

    if (!syncParameters(false))
    {
        m_pendingUpdate = false;
        m_pendingDt = 0;
        return;
    }

    const SReal dt = this->getContext()->getDt();
    const SReal dtUpdate = (m_pendingUpdate && !d_freezeHistory.getValue()) ? m_pendingDt : SReal(0);
    m_pendingUpdate = false;
    m_pendingDt = 0;

    auto& data = this->data;
    VecDeriv& f = *d_f.beginEdit();
    const VecCoord& x = d_x.getValue();
    detail::ZenerKernels<Real>::addForce(
        data.size(),
        data.elems.deviceRead(),
        data.state.deviceRead(),
        m_params.deviceRead(),
        m_history.deviceWrite(),
        (Deriv*)f.deviceWrite() + data.vertex0,
        (const Coord*)x.deviceRead() + data.vertex0,
        int(sizeof(Coord) / sizeof(Real)),
        dt, dtUpdate);
    d_f.endEdit();
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::addDForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_df,
                                                         const DataVecDeriv& d_dx)
{
    Inherit::addDForce(mparams, d_df, d_dx);
    if (!m_active) return;

    const SReal k = mparams->kFactor(); // same factor as the SofaCUDA elastic part
    if (k == 0) return;

    auto& data = this->data;
    VecDeriv& df = *d_df.beginEdit();
    const VecDeriv& dx = d_dx.getValue();
    detail::ZenerKernels<Real>::addDForce(
        data.size(),
        data.elems.deviceRead(),
        data.state.deviceRead(),
        m_params.deviceRead(),
        (Deriv*)df.deviceWrite() + data.vertex0,
        (const Deriv*)dx.deviceRead() + data.vertex0,
        int(sizeof(Deriv) / sizeof(Real)),
        this->getContext()->getDt(), k);
    d_df.endEdit();
}

/// Material matrices with the algorithmic Maxwell stiffness added on the deviatoric part,
/// for the assembled (direct solver) paths.
template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::computeEffectiveStiffness(VecMaterialStiffness& Keff) const
{
    const SReal dt = this->getContext()->getDt();
    Keff = this->materialsStiffnesses;
    const std::size_t n = std::min(Keff.size(), m_hostR.size());
    for (std::size_t i = 0; i < n; ++i)
    {
        const Real r = m_hostR[i];
        if (r == 0) continue;
        const Real g = Real(1) / (Real(1) + Real(dt) * m_hostInvTauM[i]);
        const Real mu = Keff[i](3, 3); // shear modulus / (36 V)
        const Real k = g * r * mu;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
                Keff[i](a, b) += 2 * k * ((a == b ? Real(1) : Real(0)) - Real(1.0/3.0));
        for (int a = 3; a < 6; ++a)
            Keff[i](a, a) += k;
    }
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::addKToMatrix(sofa::linearalgebra::BaseMatrix* mat, SReal kFactor, unsigned int& offset)
{
    if (!m_active) { Inherit::addKToMatrix(mat, kFactor, offset); return; }
    computeEffectiveStiffness(m_Keff);
    std::swap(this->materialsStiffnesses, m_Keff);
    Inherit::addKToMatrix(mat, kFactor, offset);
    std::swap(this->materialsStiffnesses, m_Keff);
}

/// The generic CPU assembly reads `rotations`, which the CUDA path does not update:
/// copy them from the GPU state (same convention as SofaCUDA's addKToMatrix).
template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::refreshHostRotations()
{
    auto& data = this->data;
    sofa::helper::ReadAccessor< sofa::gpu::cuda::CudaVector<typename InternalData::GPUElementState> > state = data.state;
    this->rotations.resize(data.size());
    for (int ei = 0; ei < data.size(); ++ei)
    {
        const int b = ei / BSIZE, t = ei % BSIZE;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                this->rotations[ei](j, i) = state[b].Rt[i][j][t];
    }
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::buildStiffnessMatrix(sofa::core::behavior::StiffnessMatrix* matrix)
{
    refreshHostRotations();
    if (!m_active) { Inherit::buildStiffnessMatrix(matrix); return; }
    computeEffectiveStiffness(m_Keff);
    std::swap(this->materialsStiffnesses, m_Keff);
    Inherit::buildStiffnessMatrix(matrix);
    std::swap(this->materialsStiffnesses, m_Keff);
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::handleEvent(sofa::core::objectmodel::Event* event)
{
    Inherit::handleEvent(event);
    if (sofa::simulation::AnimateEndEvent::checkEventType(event))
    {
        // the step is over: the next addForce sees the end of step positions and
        // closes the backward Euler step of the internal variables
        m_pendingDt += static_cast<sofa::simulation::AnimateEndEvent*>(event)->getDt();
        m_pendingUpdate = true;
    }
}

template<class DataTypes>
void ZenerTetrahedronFEMForceField<DataTypes>::getElementHistory(sofa::Index elem, Real ev[6], Real ef[6]) const
{
    for (int k = 0; k < 6; ++k) ev[k] = ef[k] = 0;
    if (int(elem) >= m_nbElem) return;
    const int b = elem / BSIZE, t = elem % BSIZE;
    const Real* h = m_history.hostRead() + std::size_t(b) * detail::NHIST * BSIZE + t;
    const auto& E = this->data.elems.hostRead()[b];
    const Real scale = E.cy[t] * E.dz[t]; // scaled strain = (cy dz) * strain
    for (int k = 0; k < 6; ++k)
    {
        ev[k] = h[k*BSIZE] / scale;
        ef[k] = h[(6+k)*BSIZE] / scale;
    }
}

} // namespace sofa::SofaViscoElastic
