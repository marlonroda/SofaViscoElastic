/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  ZenerTetrahedronFEMForceField: modified Zener (Maxwell arm + flow dashpot)  *
*  on top of SofaCUDA's corotational CudaTetrahedronFEMForceField.             *
*  LGPL 2.1.                                                                   *
******************************************************************************/
#pragma once

#include <SofaViscoElastic/config.h>
#include <SofaCUDA/component/solidmechanics/fem/elastic/CudaTetrahedronFEMForceField.h>
#include <sofa/gpu/cuda/CudaTypes.h>

namespace sofa::SofaViscoElastic
{

/**
 * Corotational tetrahedral FEM on the GPU with a modified Zener law
 * (Yanez et al. style: spring E_inf in parallel with a Maxwell arm (E_M, tau_M),
 * the whole thing in series with a flow dashpot), applied to the deviatoric
 * strain. The volumetric response stays the elastic one of the base component.
 *
 * Drop in replacement of TetrahedronFEMForceField template="CudaVec3f": all the
 * base Data (youngModulus = E_inf, poissonRatio, method="large", gatherPt...)
 * keep their meaning. New Data:
 *   youngModulusMaxwell  E_M, same unit as youngModulus (0 = no Maxwell arm)
 *   tauMaxwell           tau_M in scene time units
 *   tauFlow              tau_F = eta_f / mu_inf in scene time units (0 = no flow)
 * Each one is a single value or one value per tetrahedron, like youngModulus.
 *
 * Time integration: the internal variables are frozen during a time step and
 * advanced by an unconditionally stable backward Euler step at the start of the
 * next one (first addForce after AnimateEndEvent), with the algorithmic tangent
 * E_inf + E_M tau_M/(tau_M+dt) on the deviatoric part.
 */
template<class DataTypes>
class ZenerTetrahedronFEMForceField
    : public sofa::component::solidmechanics::fem::elastic::TetrahedronFEMForceField<DataTypes>
{
public:
    SOFA_CLASS(SOFA_TEMPLATE(ZenerTetrahedronFEMForceField, DataTypes),
               SOFA_TEMPLATE(sofa::component::solidmechanics::fem::elastic::TetrahedronFEMForceField, DataTypes));

    using Inherit = sofa::component::solidmechanics::fem::elastic::TetrahedronFEMForceField<DataTypes>;
    using Real = typename DataTypes::Real;
    using Coord = typename DataTypes::Coord;
    using Deriv = typename DataTypes::Deriv;
    using VecReal = typename DataTypes::VecReal;
    using VecCoord = typename DataTypes::VecCoord;
    using VecDeriv = typename DataTypes::VecDeriv;
    using DataVecCoord = sofa::DataVecCoord_t<DataTypes>;
    using DataVecDeriv = sofa::DataVecDeriv_t<DataTypes>;
    using MaterialStiffness = typename Inherit::MaterialStiffness;
    using VecMaterialStiffness = typename Inherit::VecMaterialStiffness;
    using InternalData = sofa::component::solidmechanics::fem::elastic::TetrahedronFEMForceFieldInternalData<DataTypes>;

    sofa::Data<VecReal> d_youngModulusMaxwell; ///< E_M, Young modulus of the Maxwell arm (0 = none)
    sofa::Data<VecReal> d_tauMaxwell;          ///< tau_M, relaxation time of the Maxwell arm
    sofa::Data<VecReal> d_tauFlow;             ///< tau_F = eta_f / mu_inf, flow time (0 = no flow)
    sofa::Data<bool>    d_freezeHistory;       ///< keep the internal variables constant (debug)

    void init() override;
    void reinit() override;
    void reset() override;

    void addForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_f,
                  const DataVecCoord& d_x, const DataVecDeriv& d_v) override;
    void addDForce(const sofa::core::MechanicalParams* mparams, DataVecDeriv& d_df,
                   const DataVecDeriv& d_dx) override;

    using Inherit::addKToMatrix;
    void addKToMatrix(sofa::linearalgebra::BaseMatrix* mat, SReal kFactor, unsigned int& offset) override;
    void buildStiffnessMatrix(sofa::core::behavior::StiffnessMatrix* matrix) override;

    void handleEvent(sofa::core::objectmodel::Event* event) override;

    /// Host copy of the internal variables of one element, true (unscaled) strains,
    /// corotated frame, Voigt order xx yy zz xy yz zx. For tests and probes.
    void getElementHistory(sofa::Index elem, Real ev[6], Real ef[6]) const;

protected:
    ZenerTetrahedronFEMForceField();

    bool syncParameters(bool force);
    void clearHistory();
    void computeEffectiveStiffness(VecMaterialStiffness& Keff) const;
    void refreshHostRotations();
    Real valueInElement(const VecReal& v, sofa::Index i, Real def) const;

    sofa::gpu::cuda::CudaVector<Real> m_params;  ///< [block][3][BSIZE]: r, 1/tau_M, 1/tau_F
    sofa::gpu::cuda::CudaVector<Real> m_history; ///< [block][12][BSIZE]: e_v, e_f (scaled strains)
    sofa::type::vector<Real> m_hostR;            ///< host copies of r, 1/tau_M (matrix assembly)
    sofa::type::vector<Real> m_hostInvTauM;
    VecMaterialStiffness m_Keff;

    int m_nbElem { -1 };
    bool m_active { false };
    bool m_pendingUpdate { false };
    SReal m_pendingDt { 0 };
    int m_counters[6] { -1, -1, -1, -1, -1, -1 };
};

#if !defined(SOFAVISCOELASTIC_ZENERTETRAHEDRONFEMFORCEFIELD_CPP)
extern template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<sofa::gpu::cuda::CudaVec3fTypes>;
extern template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<sofa::gpu::cuda::CudaVec3f1Types>;
#ifdef SOFA_GPU_CUDA_DOUBLE
extern template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<sofa::gpu::cuda::CudaVec3dTypes>;
extern template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<sofa::gpu::cuda::CudaVec3d1Types>;
#endif
#endif

} // namespace sofa::SofaViscoElastic
