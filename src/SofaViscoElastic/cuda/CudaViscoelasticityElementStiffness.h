/******************************************************************************
*  THE SOFA VISCOELASTIC PLUGIN - CUDA IMPLEMENTATION                         *
*  Element tangent of CudaTetrahedronViscoelasticityFEMForceField, plain C++  *
*  so that it can be tested against the addDForce kernel without SOFA.        *
******************************************************************************/
#pragma once

namespace sofa::SofaViscoElastic::cudavisco
{

/// 3x3 block K_ab of the element tangent, such that delta f_a = - K_ab delta x_b.
/// Same linearization as visco_addDForce_kernel (dP = dF S + F dS, dS = 2 Geff dE + lambda tr(dE) I):
///   K_ab = V0 [ lambda (F b_a)(F b_b)^T + Geff ( (F b_b)(F b_a)^T + (b_a . b_b) F F^T ) + (b_b . S b_a) I ]
/// shape: b1, b2, b3 (3 floats each), V0. F: 9 floats, row major. S: S00 S11 S22 S01 S02 S12.
inline void slsElementStiffnessBlock(const float* shape, const float* F, const float* S,
                                     float Geff, float lambda, int a, int b, double K[3][3])
{
    double bv[4][3];
    for (int k = 0; k < 3; ++k)
    {
        bv[1][k] = shape[k];
        bv[2][k] = shape[3 + k];
        bv[3][k] = shape[6 + k];
        bv[0][k] = -(bv[1][k] + bv[2][k] + bv[3][k]);
    }
    const double V0 = shape[9];
    const double* ba = bv[a];
    const double* bb = bv[b];

    double Fba[3], Fbb[3];
    for (int r = 0; r < 3; ++r)
    {
        Fba[r] = F[3*r]*ba[0] + F[3*r+1]*ba[1] + F[3*r+2]*ba[2];
        Fbb[r] = F[3*r]*bb[0] + F[3*r+1]*bb[1] + F[3*r+2]*bb[2];
    }
    const double dot_ab = ba[0]*bb[0] + ba[1]*bb[1] + ba[2]*bb[2];

    const double Sm[3][3] = { { S[0], S[3], S[4] },
                              { S[3], S[1], S[5] },
                              { S[4], S[5], S[2] } };
    double Sba[3];
    for (int r = 0; r < 3; ++r)
        Sba[r] = Sm[r][0]*ba[0] + Sm[r][1]*ba[1] + Sm[r][2]*ba[2];
    const double geo = bb[0]*Sba[0] + bb[1]*Sba[1] + bb[2]*Sba[2];

    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
        {
            const double FFt = F[3*r]*F[3*c] + F[3*r+1]*F[3*c+1] + F[3*r+2]*F[3*c+2];
            K[r][c] = V0 * ( lambda * Fba[r] * Fbb[c]
                           + Geff * (Fbb[r] * Fba[c] + dot_ab * FFt)
                           + (r == c ? geo : 0.0) );
        }
}

} // namespace sofa::SofaViscoElastic::cudavisco
