/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA CLASS IMPLEMENTATION                   *
******************************************************************************/
#include "CudaTetrahedronViscoelasticityFEMForceField.h"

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

    const auto& posRead = pState->read(core::vec_id::read_access::position)->getValue();
    const auto* hostPos = posRead.hostRead();

    m_elems.resize(m_nbTets);
    m_shapeInfo.resize(m_nbTets * 10);
    m_viscoHistory.resize(m_nbTets * 6);
    m_currentF.resize(m_nbTets * 9);
    m_currentS.resize(m_nbTets * 6);
    m_elemStiffness.resize(m_nbTets * 16);

    // Initialize history, currentF (identity), and currentS (zero)
    float* hVisco = m_viscoHistory.hostWrite();
    float* hF = m_currentF.hostWrite();
    float* hS = m_currentS.hostWrite();
    for (unsigned int i = 0; i < m_nbTets * 6; ++i)
    {
        hVisco[i] = 0.0f;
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

        float b0[3] = {
            -(b1[0] + b2[0] + b3[0]),
            -(b1[1] + b2[1] + b3[1]),
            -(b1[2] + b2[2] + b3[2])
        };

        const float* all_b[4] = { b0, b1, b2, b3 };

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

        // Precompute 16 elemental stiffness blocks K_ab (3x3 each) for long-term elasticity
        // K_ab = V0 * [ lambda * (b_a (x) b_b) + G0 * ( (b_b (x) b_a) + (b_a . b_b) * I ) ]
        for (int a = 0; a < 4; ++a)
        {
            for (int b = 0; b < 4; ++b)
            {
                type::Mat<3, 3, float> Kab;
                float dot_ab = all_b[a][0]*all_b[b][0] + all_b[a][1]*all_b[b][1] + all_b[a][2]*all_b[b][2];

                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        float term1 = m_lambda * all_b[a][r] * all_b[b][c];
                        float term2 = m_G0 * all_b[b][r] * all_b[a][c];
                        float term3 = (r == c) ? (m_G0 * dot_ab) : 0.0f;
                        Kab[r][c] = V0 * (term1 + term2 + term3);
                    }
                }
                m_elemStiffness[i * 16 + a * 4 + b] = Kab;
            }
        }
    }

    // Trigger device memory sync
    m_elems.deviceWrite();
    m_shapeInfo.deviceWrite();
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

    float dt = (float)this->getContext()->getDt();
    float ratio = (dt > 1e-8f) ? (m_tau / dt) : 100.0f;
    float alpha = ratio / (1.0f + ratio);
    float Geff = m_G0 + alpha * m_G1;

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

    // Direct block write for CompressedRowSparseMatrix<Mat3x3f>
    if (auto* crsmat_f = dynamic_cast<sofa::linearalgebra::CompressedRowSparseMatrix<type::Mat<3,3,float>>*>(mat))
    {
        int offd3 = offset / 3;
        const auto* hostElems = m_elems.hostRead();

        for (unsigned int e = 0; e < m_nbTets; ++e)
        {
            const auto& tet = hostElems[e];
            int nodes[4] = { tet.x, tet.y, tet.z, tet.w };

            for (int a = 0; a < 4; ++a)
            {
                int na = offd3 + nodes[a];
                for (int b = 0; b < 4; ++b)
                {
                    int nb = offd3 + nodes[b];
                    const auto& Kab = m_elemStiffness[e * 16 + a * 4 + b];
                    *crsmat_f->wblock(na, nb, true) += Kab * (float)(-k);
                }
            }
        }
        return;
    }

    // Direct block write for CompressedRowSparseMatrix<Mat3x3d>
    if (auto* crsmat_d = dynamic_cast<sofa::linearalgebra::CompressedRowSparseMatrix<type::Mat<3,3,double>>*>(mat))
    {
        int offd3 = offset / 3;
        const auto* hostElems = m_elems.hostRead();

        for (unsigned int e = 0; e < m_nbTets; ++e)
        {
            const auto& tet = hostElems[e];
            int nodes[4] = { tet.x, tet.y, tet.z, tet.w };

            for (int a = 0; a < 4; ++a)
            {
                int na = offd3 + nodes[a];
                for (int b = 0; b < 4; ++b)
                {
                    int nb = offd3 + nodes[b];
                    const auto& Kab = m_elemStiffness[e * 16 + a * 4 + b];
                    type::Mat<3, 3, double> Kab_d;
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c)
                            Kab_d[r][c] = (double)Kab[r][c] * (-k);
                    *crsmat_d->wblock(na, nb, true) += Kab_d;
                }
            }
        }
        return;
    }

    // Generic fallback: mat->add
    const auto* hostElems = m_elems.hostRead();
    for (unsigned int e = 0; e < m_nbTets; ++e)
    {
        const auto& tet = hostElems[e];
        int nodes[4] = { tet.x, tet.y, tet.z, tet.w };

        for (int a = 0; a < 4; ++a)
        {
            int na = offset + 3 * nodes[a];
            for (int b = 0; b < 4; ++b)
            {
                int nb = offset + 3 * nodes[b];
                const auto& Kab = m_elemStiffness[e * 16 + a * 4 + b];
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        mat->add(na + r, nb + c, (SReal)(-Kab[r][c] * k));
                    }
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
    const float* hostShape = m_shapeInfo.hostRead();

    float dt = (float)this->getContext()->getDt();
    float ratio = (dt > 1e-8f) ? (m_tau / dt) : 100.0f;
    float alpha = ratio / (1.0f + ratio);
    float Geff = m_G0 + alpha * m_G1;

    for (unsigned int e = 0; e < m_nbTets; ++e)
    {
        const auto& tet = hostElems[e];
        int nodes[4] = { tet.x, tet.y, tet.z, tet.w };

        const float* s = hostShape + e * 10;
        const float b1[3] = { s[0], s[1], s[2] };
        const float b2[3] = { s[3], s[4], s[5] };
        const float b3[3] = { s[6], s[7], s[8] };
        const float b0[3] = { -(b1[0]+b2[0]+b3[0]), -(b1[1]+b2[1]+b3[1]), -(b1[2]+b2[2]+b3[2]) };
        const float V0 = s[9];
        const float* all_b[4] = { b0, b1, b2, b3 };

        const float* F = hostF + e * 9;
        // btilde_a = F * b_a
        float bt[4][3];
        for (int a = 0; a < 4; ++a)
        {
            bt[a][0] = F[0]*all_b[a][0] + F[1]*all_b[a][1] + F[2]*all_b[a][2];
            bt[a][1] = F[3]*all_b[a][0] + F[4]*all_b[a][1] + F[5]*all_b[a][2];
            bt[a][2] = F[6]*all_b[a][0] + F[7]*all_b[a][1] + F[8]*all_b[a][2];
        }

        // FFt = F * F^T
        float FFt[3][3];
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
            {
                FFt[r][c] = F[r*3+0]*F[c*3+0] + F[r*3+1]*F[c*3+1] + F[r*3+2]*F[c*3+2];
            }
        }

        for (int a = 0; a < 4; ++a)
        {
            int na = 3 * nodes[a];
            for (int b = 0; b < 4; ++b)
            {
                int nb = 3 * nodes[b];
                float dot_ab = all_b[a][0]*all_b[b][0] + all_b[a][1]*all_b[b][1] + all_b[a][2]*all_b[b][2];
                for (int r = 0; r < 3; ++r)
                {
                    for (int c = 0; c < 3; ++c)
                    {
                        float k_rc = V0 * (
                            m_lambda * bt[a][r] * bt[b][c] +
                            Geff * (bt[b][r] * bt[a][c] + dot_ab * FFt[r][c])
                        );
                        dfdx(na + r, nb + c) += (SReal)(-k_rc);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// SOFA FACTORY REGISTRATION
static int CudaTetrahedronViscoelasticityFEMForceFieldClass = core::RegisterObject("CUDA Viscoelastic tetrahedral FEM forcefield")
    .add< CudaTetrahedronViscoelasticityFEMForceField >();

} // namespace sofa::SofaViscoElastic
