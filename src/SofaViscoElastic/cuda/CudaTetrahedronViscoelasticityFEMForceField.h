/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
******************************************************************************/
#pragma once

#include <SofaViscoElastic/config.h>
#include <sofa/core/behavior/ForceField.h>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/gpu/cuda/CudaTypes.h>
#include <sofa/gpu/cuda/CudaBaseVector.h>
#include <sofa/helper/OptionsGroup.h>
#include <sofa/linearalgebra/BaseMatrix.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <string>

namespace sofa::SofaViscoElastic
{

using namespace sofa::gpu::cuda;

class SOFAVISCOELASTIC_API CudaTetrahedronViscoelasticityFEMForceField : public core::behavior::ForceField<CudaVec3fTypes>
{
public:
    SOFA_CLASS(CudaTetrahedronViscoelasticityFEMForceField, core::behavior::ForceField<CudaVec3fTypes>);

    typedef CudaVec3fTypes DataTypes;
    typedef core::behavior::ForceField<DataTypes> Inherited;
    typedef typename DataTypes::VecCoord VecCoord;
    typedef typename DataTypes::VecDeriv VecDeriv;
    typedef typename DataTypes::Coord Coord;
    typedef typename DataTypes::Deriv Deriv;
    typedef typename Coord::value_type Real;

    typedef core::objectmodel::Data<VecCoord> DataVecCoord;
    typedef core::objectmodel::Data<VecDeriv> DataVecDeriv;

    Data<std::string> d_parameterSet;
    Data<std::string> d_materialName;
    SingleLink<CudaTetrahedronViscoelasticityFEMForceField, core::topology::BaseMeshTopology, BaseLink::FLAG_STOREPATH | BaseLink::FLAG_STRONGLINK> l_topology;

    CudaTetrahedronViscoelasticityFEMForceField();
    virtual ~CudaTetrahedronViscoelasticityFEMForceField() override;

    void init() override;
    void reinit() override;

    void addForce(const core::MechanicalParams* mparams, DataVecDeriv& d_f, const DataVecCoord& d_x, const DataVecDeriv& d_v) override;
    void addDForce(const core::MechanicalParams* mparams, DataVecDeriv& d_df, const DataVecCoord& d_dx) override;
    void addKToMatrix(sofa::linearalgebra::BaseMatrix* mat, SReal k, unsigned int& offset) override;
    void buildStiffnessMatrix(core::behavior::StiffnessMatrix* matrix) override;
    void buildDampingMatrix(core::behavior::DampingMatrix*) override {}
    void handleEvent(core::objectmodel::Event* event) override;

    SReal getPotentialEnergy(const core::MechanicalParams*, const DataVecCoord&) const override { return 0.0; }

    void draw(const core::visual::VisualParams*) override {}
    void computeBBox(const core::ExecParams*, bool) override {}

private:
    float m_G0 = 1.0f;
    float m_G1 = 0.5f;
    float m_tau = 0.5f;
    float m_lambda = 1.0f;

    unsigned int m_nbTets = 0;
    unsigned int m_nbVertices = 0;

    struct GPUTetra { int x, y, z, w; };

    CudaVector<GPUTetra> m_elems;     // Connectivity (nbTets)
    CudaVector<float> m_shapeInfo;    // (nbTets * 10): b1(3), b2(3), b3(3), V0(1)
    CudaVector<float> m_viscoPrev;    // (nbTets * 6): Evisc committed at the end of the previous step
    CudaVector<float> m_viscoHistory; // (nbTets * 6): trial Evisc00, Evisc11, Evisc22, Evisc01, Evisc02, Evisc12
    bool m_trialValid = false;        // an addForce ran since the last commit
    CudaVector<float> m_currentF;     // (nbTets * 9)
    CudaVector<float> m_currentS;     // (nbTets * 6)

    float effectiveShearModulus() const;

    void parseParameters();
    void computeShapeVectorsAndStiffness();
};

} // namespace sofa::SofaViscoElastic
