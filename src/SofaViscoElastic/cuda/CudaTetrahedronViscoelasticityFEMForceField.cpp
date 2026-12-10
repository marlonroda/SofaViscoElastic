/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA CLASS IMPLEMENTATION                   *
******************************************************************************/
#include "CudaTetrahedronViscoelasticityFEMForceField.h"
#include "CudaViscoelasticityElementStiffness.h"
#include <sofa/simulation/AnimateEndEvent.h>

#include <sofa/core/ObjectFactory.h>
#include <sofa/core/MechanicalParams.h>
#include <sofa/core/behavior/BaseLocalForceFieldMatrix.h>
#include <sofa/core/behavior/ForceField.inl>
#include <sofa/core/topology/BaseMeshTopology.h>
#include <sofa/linearalgebra/CompressedRowSparseMatrix.h>
#include <sstream>
#include <cmath>
#include <iostream>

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
);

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
);
}

namespace sofa::SofaViscoElastic
{

CudaTetrahedronViscoelasticityFEMForceField::CudaTetrahedronViscoelasticityFEMForceField()
    : d_parameterSet(initData(&d_parameterSet, "ParameterSet", "Global parameters specifying the viscoelastic material (G0, G1, tau, lambda)"))
    , d_materialName(initData(&d_materialName, std::string("SLSMaxwellFirstOrder"), "materialName", "Name of the viscoelastic material model"))
    , l_topology(initLink("topology", "Link to the mesh topology container"))
{
    this->f_listening.setValue(true); // AnimateEndEvent commits the viscous history
}

CudaTetrahedronViscoelasticityFEMForceField::~CudaTetrahedronViscoelasticityFEMForceField() = default;

void CudaTetrahedronViscoelasticityFEMForceField::parseParameters()
{
    const std::string& pStr = d_parameterSet.getValue();
    if (!pStr.empty())
    {
        std::istringstream iss(pStr);
        float p0, p1, p2, p3;
        if (iss >> p0) m_G0 = p0;
        if (iss >> p1) m_G1 = p1;
        if (iss >> p2) m_tau = p2;
        if (iss >> p3) m_lambda = p3;
    }

    std::cout << "[CudaTetrahedronViscoelasticityFEMForceField] Initialized with G0="
              << m_G0 << ", G1=" << m_G1 << ", tau=" << m_tau << ", lambda=" << m_lambda << std::endl;
}

void CudaTetrahedronViscoelasticityFEMForceField::computeShapeVectorsAndStiffness()
{
    core::topology::BaseMeshTopology* topo = l_topology.get();
    if (!topo)
    {
        topo = this->getContext()->get<core::topology::BaseMeshTopology>();
    }
    if (!topo)
    {
        std::cerr << "[CudaTetrahedronViscoelasticityFEMForceField] Error: BaseMeshTopology link not found!" << std::endl;
        return;
    }

    m_nbTets = topo->getNbTetrahedra();
    m_nbVertices = topo->getNbPoints();

    if (m_nbTets == 0) return;

    auto pState = this->mstate.get();
    if (!pState)
    {
        pState = this->getContext()->get<core::behavior::MechanicalState<CudaVec3fTypes>>();
    }
    if (!pState)
    {
        std::cerr << "[CudaTetrahedronViscoelasticityFEMForceField] Error: MechanicalState<CudaVec3f> not found!" << std::endl;
        return;
    }

    // reference configuration = rest positions (as in the CPU TetrahedronViscoelasticityFEMForceField),
    // so that reinit() during a simulation does not redefine the rest shape
    const auto& posRead = pState->read(core::vec_id::read_access::restPosition)->getValue();
    const auto* hostPos = posRead.hostRead();

    m_elems.resize(m_nbTets);
    m_shapeInfo.resize(m_nbTets * 10);
    m_viscoPrev.resize(m_nbTets * 6);
    m_viscoHistory.resize(m_nbTets * 6);
    m_currentF.resize(m_nbTets * 9);
    m_currentS.resize(m_nbTets * 6);
    m_trialValid = false;

    // Initialize history, currentF (identity), and currentS (zero)
    float* hVisco = m_viscoHistory.hostWrite();
    float* hPrev = m_viscoPrev.hostWrite();
    float* hF = m_currentF.hostWrite();
    float* hS = m_currentS.hostWrite();
    for (unsigned int i = 0; i < m_nbTets * 6; ++i)
    {
        hVisco[i] = 0.0f;
        hPrev[i] = 0.0f;
        hS[i] = 0.0f;
    }
    for (unsigned int i = 0; i < m_nbTets; ++i)
    {
        int o = i * 9;
        hF[o+0]=1.0f; hF[o+1]=0.0f; hF[o+2]=0.0f;
        hF[o+3]=0.0f; hF[o+4]=1.0f; hF[o+5]=0.0f;
        hF[o+6]=0.0f; hF[o+7]=0.0f; hF[o+8]=1.0f;
    }

    for (unsigned int i = 0; i < m_nbTets; ++i)
    {
        const auto& tet = topo->getTetrahedron(i);
        GPUTetra t;
        t.x = tet[0]; t.y = tet[1]; t.z = tet[2]; t.w = tet[3];
        m_elems.hostWrite()[i] = t;

        const auto& p0 = hostPos[t.x];
        const auto& p1 = hostPos[t.y];
        const auto& p2 = hostPos[t.z];
        const auto& p3 = hostPos[t.w];

        // 6 * Volume = (p1 - p0) . ((p2 - p0) x (p3 - p0))
        float d10[3] = { (float)(p1[0] - p0[0]), (float)(p1[1] - p0[1]), (float)(p1[2] - p0[2]) };
        float d20[3] = { (float)(p2[0] - p0[0]), (float)(p2[1] - p0[1]), (float)(p2[2] - p0[2]) };
        float d30[3] = { (float)(p3[0] - p0[0]), (float)(p3[1] - p0[1]), (float)(p3[2] - p0[2]) };

        float c23[3] = {
            d20[1]*d30[2] - d20[2]*d30[1],
            d20[2]*d30[0] - d20[0]*d30[2],
            d20[0]*d30[1] - d20[1]*d30[0]
        };
        float vol6 = d10[0]*c23[0] + d10[1]*c23[1] + d10[2]*c23[2];
        float V0 = std::abs(vol6) / 6.0f;
        if (V0 < 1e-18f) V0 = 1e-18f;

        float invVol6 = 1.0f / vol6;

        // Shape vectors b_j for j = 1, 2, 3
        float b1[3] = {
            (d20[1]*d30[2] - d20[2]*d30[1]) * invVol6,
            (d20[2]*d30[0] - d20[0]*d30[2]) * invVol6,
            (d20[0]*d30[1] - d20[1]*d30[0]) * invVol6
        };

        float b2[3] = {
            (d30[1]*d10[2] - d30[2]*d10[1]) * invVol6,
            (d30[2]*d10[0] - d30[0]*d10[2]) * invVol6,
            (d30[0]*d10[1] - d30[1]*d10[0]) * invVol6
        };

        float b3[3] = {
            (d10[1]*d20[2] - d10[2]*d20[1]) * invVol6,
            (d10[2]*d20[0] - d10[0]*d20[2]) * invVol6,
            (d10[0]*d20[1] - d10[1]*d20[0]) * invVol6
        };

        int s_off = i * 10;
        m_shapeInfo.hostWrite()[s_off + 0] = b1[0];
        m_shapeInfo.hostWrite()[s_off + 1] = b1[1];
        m_shapeInfo.hostWrite()[s_off + 2] = b1[2];
        m_shapeInfo.hostWrite()[s_off + 3] = b2[0];
        m_shapeInfo.hostWrite()[s_off + 4] = b2[1];
        m_shapeInfo.hostWrite()[s_off + 5] = b2[2];
        m_shapeInfo.hostWrite()[s_off + 6] = b3[0];
        m_shapeInfo.hostWrite()[s_off + 7] = b3[1];
        m_shapeInfo.hostWrite()[s_off + 8] = b3[2];
        m_shapeInfo.hostWrite()[s_off + 9] = V0;

    }

    // Trigger device memory sync
    m_elems.deviceWrite();
    m_shapeInfo.deviceWrite();
    m_viscoPrev.deviceWrite();
    m_viscoHistory.deviceWrite();
    m_currentF.deviceWrite();
    m_currentS.deviceWrite();
}

void CudaTetrahedronViscoelasticityFEMForceField::init()
{
    Inherited::init();
    parseParameters();
    computeShapeVectorsAndStiffness();
}

void CudaTetrahedronViscoelasticityFEMForceField::reinit()
{
    Inherited::reinit();
    parseParameters();
    computeShapeVectorsAndStiffness();
}

void CudaTetrahedronViscoelasticityFEMForceField::addForce(
    const core::MechanicalParams* /* mparams */,
    DataVecDeriv& d_f,
    const DataVecCoord& d_x,
    const DataVecDeriv& /* d_v */)
{
    if (m_nbTets == 0) return;

    float dt = (float)this->getContext()->getDt();

    const float* dev_x = (const float*)d_x.getValue().deviceRead();
    float* dev_f = (float*)d_f.beginEdit()->deviceWrite();

    ViscoelasticFEMForceFieldCuda3f_addForce(
        m_nbTets,
        m_nbVertices,
        dev_x,
        dev_f,
        m_elems.deviceRead(),
        m_shapeInfo.deviceRead(),
        m_viscoPrev.deviceRead(),
        m_viscoHistory.deviceWrite(),
        m_currentF.deviceWrite(),
        m_currentS.deviceWrite(),
        dt,
        m_G0,
        m_G1,
        m_tau,
        m_lambda
    );

    d_f.endEdit();
    m_trialValid = true;
}

void CudaTetrahedronViscoelasticityFEMForceField::handleEvent(core::objectmodel::Event* event)
{
    Inherited::handleEvent(event);
    if (sofa::simulation::AnimateEndEvent::checkEventType(event) && m_trialValid)
    {
        // the trial history of the last addForce of the step becomes the committed one
        m_viscoPrev.swap(m_viscoHistory);
        m_trialValid = false;
    }
}

float CudaTetrahedronViscoelasticityFEMForceField::effectiveShearModulus() const
{
    const float dt = (float)this->getContext()->getDt();
    const float ratio = (dt > 1e-8f) ? (m_tau / dt) : 100.0f;
    return m_G0 + ratio / (1.0f + ratio) * m_G1;
}

void CudaTetrahedronViscoelasticityFEMForceField::addDForce(
    const core::MechanicalParams* mparams,
    DataVecDeriv& d_df,
    const DataVecCoord& d_dx)
{
    if (m_nbTets == 0) return;

    float kFactor = (float)mparams->kFactor();

    const float* dev_dx = (const float*)d_dx.getValue().deviceRead();
    float* dev_df = (float*)d_df.beginEdit()->deviceWrite();

    const float Geff = effectiveShearModulus();

    ViscoelasticFEMForceFieldCuda3f_addDForce(
        m_nbTets,
        m_nbVertices,
        dev_dx,
        dev_df,
        m_elems.deviceRead(),
        m_shapeInfo.deviceRead(),
        m_currentF.deviceRead(),
        m_currentS.deviceRead(),
        kFactor,
        Geff,
        m_lambda
    );

    d_df.endEdit();
}

void CudaTetrahedronViscoelasticityFEMForceField::addKToMatrix(
    sofa::linearalgebra::BaseMatrix* mat,
    SReal k,
    unsigned int& offset)
{
    if (m_nbTets == 0) return;

    // Same tangent as addDForce: current F and S, Geff, plus the geometric term
    const auto* hostElems = m_elems.hostRead();
    const float* hostF = m_currentF.hostRead();
    const float* hostS = m_currentS.hostRead();
    const float* hostShape = m_shapeInfo.hostRead();
    const float Geff = effectiveShearModulus();

    auto* crsmat_f = dynamic_cast<sofa::linearalgebra::CompressedRowSparseMatrix<type::Mat<3,3,float>>*>(mat);
    auto* crsmat_d = dynamic_cast<sofa::linearalgebra::CompressedRowSparseMatrix<type::Mat<3,3,double>>*>(mat);
    const int offd3 = offset / 3;

    for (unsigned int e = 0; e < m_nbTets; ++e)
    {
        const auto& tet = hostElems[e];
        const int nodes[4] = { tet.x, tet.y, tet.z, tet.w };
        for (int a = 0; a < 4; ++a)
        {
            for (int b = 0; b < 4; ++b)
            {
                double K[3][3];
                cudavisco::slsElementStiffnessBlock(hostShape + e * 10, hostF + e * 9, hostS + e * 6,
                                                    Geff, m_lambda, a, b, K);
                if (crsmat_f)
                {
                    type::Mat<3, 3, float> B;
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) B[r][c] = (float)(-K[r][c] * k);
                    *crsmat_f->wblock(offd3 + nodes[a], offd3 + nodes[b], true) += B;
                }
                else if (crsmat_d)
                {
                    type::Mat<3, 3, double> B;
                    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) B[r][c] = -K[r][c] * k;
                    *crsmat_d->wblock(offd3 + nodes[a], offd3 + nodes[b], true) += B;
                }
                else
                {
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            mat->add(offset + 3 * nodes[a] + r, offset + 3 * nodes[b] + c, (SReal)(-K[r][c] * k));
                }
            }
        }
    }
}

void CudaTetrahedronViscoelasticityFEMForceField::buildStiffnessMatrix(
    core::behavior::StiffnessMatrix* matrix)
{
    if (m_nbTets == 0) return;

    auto pState = this->mstate.get();
    if (!pState)
    {
        pState = this->getContext()->get<core::behavior::MechanicalState<CudaVec3fTypes>>();
    }
    if (!pState) return;

    auto dfdx = matrix->getForceDerivativeIn(pState).withRespectToPositionsIn(pState);
    const auto* hostElems = m_elems.hostRead();
    const float* hostF = m_currentF.hostRead();
    const float* hostS = m_currentS.hostRead();
    const float* hostShape = m_shapeInfo.hostRead();
    const float Geff = effectiveShearModulus();

    for (unsigned int e = 0; e < m_nbTets; ++e)
    {
        const auto& tet = hostElems[e];
        const int nodes[4] = { tet.x, tet.y, tet.z, tet.w };
        for (int a = 0; a < 4; ++a)
        {
            for (int b = 0; b < 4; ++b)
            {
                double K[3][3];
                cudavisco::slsElementStiffnessBlock(hostShape + e * 10, hostF + e * 9, hostS + e * 6,
                                                    Geff, m_lambda, a, b, K);
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c)
                        dfdx(3 * nodes[a] + r, 3 * nodes[b] + c) += (SReal)(-K[r][c]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// SOFA FACTORY REGISTRATION (explicit, called from registerObjects in init.cpp;
// the implicit RegisterObject is deprecated and goes away after v26.12)
void registerCudaTetrahedronViscoelasticityFEMForceField(sofa::core::ObjectFactory* factory)
{
    factory->registerObjects(core::ObjectRegistrationData("CUDA Viscoelastic tetrahedral FEM forcefield")
        .add< CudaTetrahedronViscoelasticityFEMForceField >());
}

} // namespace sofa::SofaViscoElastic
