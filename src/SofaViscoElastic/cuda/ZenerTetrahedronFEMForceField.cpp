/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  ZenerTetrahedronFEMForceField: modified Zener (Maxwell arm + flow dashpot)  *
*  on top of SofaCUDA's corotational CudaTetrahedronFEMForceField.             *
*  LGPL 2.1.                                                                   *
******************************************************************************/
#define SOFAVISCOELASTIC_ZENERTETRAHEDRONFEMFORCEFIELD_CPP
#include <SofaViscoElastic/cuda/ZenerTetrahedronFEMForceField.inl>
#include <sofa/core/behavior/ForceField.inl>
#include <sofa/core/ObjectFactory.h>

namespace sofa::SofaViscoElastic
{
using namespace sofa::gpu::cuda;

template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<CudaVec3fTypes>;
template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<CudaVec3f1Types>;
#ifdef SOFA_GPU_CUDA_DOUBLE
template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<CudaVec3dTypes>;
template class SOFAVISCOELASTIC_API ZenerTetrahedronFEMForceField<CudaVec3d1Types>;
#endif

// Explicit registration, called from registerObjects in init.cpp
void registerZenerTetrahedronFEMForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(sofa::core::ObjectRegistrationData(
        "Corotational tetrahedral FEM on CUDA with a modified Zener viscoelastic law "
        "(spring + Maxwell arm, in series with a flow dashpot, deviatoric part). "
        "Drop in replacement of TetrahedronFEMForceField template=CudaVec3f.")
        .add< ZenerTetrahedronFEMForceField<CudaVec3fTypes> >(true)
        .add< ZenerTetrahedronFEMForceField<CudaVec3f1Types> >()
#ifdef SOFA_GPU_CUDA_DOUBLE
        .add< ZenerTetrahedronFEMForceField<CudaVec3dTypes> >()
        .add< ZenerTetrahedronFEMForceField<CudaVec3d1Types> >()
#endif
    );
}

} // namespace sofa::SofaViscoElastic
