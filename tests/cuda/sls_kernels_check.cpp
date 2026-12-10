// Runs the kernels of cuda/CudaTetrahedronViscoelasticityFEMForceField.cu on the CPU,
// unchanged, with the host setup of its .cpp, to check them numerically.
// Build: python3 extract_sls_kernels.py && g++ -O2 -std=c++17 -I../../src sls_kernels_check.cpp -o sls_kernels_check
#include "sls_kernels_host.h"   // python3 extract_sls_kernels.py
#include <SofaViscoElastic/cuda/CudaViscoelasticityElementStiffness.h>
#include <vector>
#include <array>
#include <cmath>
#include <cstdio>
#include <algorithm>

static double g_load = 0.02;
struct Sls
{
    std::vector<float3> X;
    std::vector<int4> tets;
    std::vector<float> shape, hist, prev, F, S;
    void commit() { prev.swap(hist); } // what handleEvent(AnimateEndEvent) does
    float G0, G1, tau, lambda;

    void init()
    {
        const int n = int(tets.size());
        shape.assign(n*10, 0); hist.assign(n*6, 0); prev.assign(n*6, 0); F.assign(n*9, 0); S.assign(n*6, 0);
        for (int i = 0; i < n; ++i)
        {
            const int4 t = tets[i];
            const float3 p0 = X[t.x], p1 = X[t.y], p2 = X[t.z], p3 = X[t.w];
            float d10[3] = {p1.x-p0.x, p1.y-p0.y, p1.z-p0.z};
            float d20[3] = {p2.x-p0.x, p2.y-p0.y, p2.z-p0.z};
            float d30[3] = {p3.x-p0.x, p3.y-p0.y, p3.z-p0.z};
            float c23[3] = {d20[1]*d30[2]-d20[2]*d30[1], d20[2]*d30[0]-d20[0]*d30[2], d20[0]*d30[1]-d20[1]*d30[0]};
            float vol6 = d10[0]*c23[0] + d10[1]*c23[1] + d10[2]*c23[2];
            float V0 = std::fabs(vol6)/6.0f;
            float inv = 1.0f/vol6;
            float b1[3] = {(d20[1]*d30[2]-d20[2]*d30[1])*inv, (d20[2]*d30[0]-d20[0]*d30[2])*inv, (d20[0]*d30[1]-d20[1]*d30[0])*inv};
            float b2[3] = {(d30[1]*d10[2]-d30[2]*d10[1])*inv, (d30[2]*d10[0]-d30[0]*d10[2])*inv, (d30[0]*d10[1]-d30[1]*d10[0])*inv};
            float b3[3] = {(d10[1]*d20[2]-d10[2]*d20[1])*inv, (d10[2]*d20[0]-d10[0]*d20[2])*inv, (d10[0]*d20[1]-d10[1]*d20[0])*inv};
            float* s = &shape[i*10];
            for (int k = 0; k < 3; ++k) { s[k] = b1[k]; s[3+k] = b2[k]; s[6+k] = b3[k]; }
            s[9] = V0;
        }
    }
    void addForce(std::vector<float3>& x, std::vector<float3>& f, float dt)
    {
        for (unsigned i = 0; i < tets.size(); ++i)
        { g_idx = i; visco_addForce_kernel(tets.size(), x.data(), f.data(), tets.data(), shape.data(), prev.data(), hist.data(), F.data(), S.data(), dt, G0, G1, tau, lambda); }
    }
    void addDForce(std::vector<float3>& dx, std::vector<float3>& df, float k, float dt)
    {
        float ratio = (dt > 1e-8f) ? (tau / dt) : 100.0f;
        float Geff = G0 + ratio/(1+ratio)*G1;           // as in the .cpp
        for (unsigned i = 0; i < tets.size(); ++i)
        { g_idx = i; visco_addDForce_kernel(tets.size(), dx.data(), df.data(), tets.data(), shape.data(), F.data(), S.data(), k, Geff, lambda); }
    }
};

static void makeCube(Sls& m, int n, float L)
{
    auto id = [n](int i, int j, int k) { return i + (n+1)*(j + (n+1)*k); };
    m.X.resize((n+1)*(n+1)*(n+1));
    for (int k = 0; k <= n; ++k) for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i)
        m.X[id(i,j,k)] = {L*i/n, L*j/n, L*k/n};
    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i)
        for (auto& p : perms)
        {
            int c[3] = {0,0,0}; int t[4]; t[0] = id(i,j,k);
            for (int s = 0; s < 3; ++s) { c[p[s]] = 1; t[s+1] = id(i+c[0], j+c[1], k+c[2]); }
            m.tets.push_back({t[0],t[1],t[2],t[3]});
        }
}

static bool solveDense(std::vector<double>& A, std::vector<double>& b, int n)
{
    for (int c = 0; c < n; ++c)
    {
        int p = c;
        for (int i = c+1; i < n; ++i) if (std::fabs(A[i*n+c]) > std::fabs(A[p*n+c])) p = i;
        if (std::fabs(A[p*n+c]) < 1e-300) return false;
        if (p != c) { for (int j = 0; j < n; ++j) std::swap(A[c*n+j], A[p*n+j]); std::swap(b[c], b[p]); }
        for (int i = c+1; i < n; ++i) { double f = A[i*n+c]/A[c*n+c]; for (int j = c; j < n; ++j) A[i*n+j] -= f*A[c*n+j]; b[i] -= f*b[c]; }
    }
    for (int i = n-1; i >= 0; --i) { double s = b[i]; for (int j = i+1; j < n; ++j) s -= A[i*n+j]*b[j]; b[i] = s/A[i*n+i]; }
    return true;
}

float& comp(float3& v, int k) { return k == 0 ? v.x : (k == 1 ? v.y : v.z); }

// Uniaxial creep, one linear solve per step like EulerImplicitSolver with negligible mass.
// callsPerStep > 1 emulates extra addForce evaluations within a step (Newton, other solvers).
static double creep(double Einf, double nu, double EM, double tauM, double dt, double T, int callsPerStep, bool print)
{
    Sls m; makeCube(m, 2, 10.0f);
    m.G0 = float(Einf/(2*(1+nu))); m.G1 = float(EM/(2*(1+nu))); m.tau = float(tauM);
    m.lambda = float(Einf*nu/((1+nu)*(1-2*nu)));
    m.init();
    const float L = 10.0f; const int nn = int(m.X.size()), nd = 3*nn;
    const double sigma0 = g_load*Einf;
    std::vector<double> fext(nd, 0.0);
    for (auto& t : m.tets)
    {
        int v[4] = {t.x,t.y,t.z,t.w}, top[4], c = 0;
        for (int s = 0; s < 4; ++s) if (std::fabs(m.X[v[s]].z - L) < 1e-5) top[c++] = v[s];
        if (c == 3)
        {
            float3 a = m.X[top[0]], b = m.X[top[1]], cc = m.X[top[2]];
            double u[3] = {b.x-a.x, b.y-a.y, b.z-a.z}, w[3] = {cc.x-a.x, cc.y-a.y, cc.z-a.z};
            double cr[3] = {u[1]*w[2]-u[2]*w[1], u[2]*w[0]-u[0]*w[2], u[0]*w[1]-u[1]*w[0]};
            double area = 0.5*std::sqrt(cr[0]*cr[0]+cr[1]*cr[1]+cr[2]*cr[2]);
            for (int s = 0; s < 3; ++s) fext[3*top[s]+2] -= 0 , fext[3*top[s]+2] += sigma0*area/3;
        }
    }
    std::vector<int> freeIdx;
    for (int i = 0; i < nn; ++i) { float p[3] = {m.X[i].x, m.X[i].y, m.X[i].z}; for (int k = 0; k < 3; ++k) if (std::fabs(p[k]) > 1e-5) freeIdx.push_back(3*i+k); }
    const int nf = int(freeIdx.size());
    std::vector<float3> x = m.X;
    // analytic: shear SLS (G0, G1, tau) and bulk SLS (lambda + 2G0/3, 2G1/3, tau)
    const double mu = m.G0, muM = m.G1, Kb = m.lambda + 2*mu/3, KM = 2*muM/3;
    const double tcG = tauM*(mu+muM)/mu, tcK = tauM*(Kb+KM)/Kb;
    double maxErr = 0;
    const int nsteps = int(std::lround(T/dt));
    for (int step = 0; step < nsteps; ++step)
    {
        std::vector<float3> f;
        for (int c = 0; c < callsPerStep; ++c) { f.assign(nn, {0,0,0}); m.addForce(x, f, float(dt)); }
        std::vector<double> r(nf), K(std::size_t(nf)*nf);
        for (int a = 0; a < nf; ++a) { int g = freeIdx[a]; r[a] = -(double(comp(f[g/3], g%3)) + fext[g]); }
        for (int b = 0; b < nf; ++b)
        {
            std::vector<float3> dX(nn, {0,0,0}), df(nn, {0,0,0});
            comp(dX[freeIdx[b]/3], freeIdx[b]%3) = 1;
            m.addDForce(dX, df, 1.0f, float(dt));
            for (int a = 0; a < nf; ++a) K[std::size_t(a)*nf+b] = comp(df[freeIdx[a]/3], freeIdx[a]%3);
        }
        solveDense(K, r, nf);
        for (int a = 0; a < nf; ++a) comp(x[freeIdx[a]/3], freeIdx[a]%3) += float(r[a]);
        m.commit(); // AnimateEndEvent
        double uz = 0; int cnt = 0;
        for (int i = 0; i < nn; ++i) if (std::fabs(m.X[i].z - L) < 1e-5) { uz += x[i].z - m.X[i].z; ++cnt; }
        const double eps = uz/cnt/L, t = (step+1)*dt;
        const double JG = 1/mu - muM/(mu*(mu+muM))*std::exp(-t/tcG);
        const double JK = 1/Kb - KM/(Kb*(Kb+KM))*std::exp(-t/tcK);
        const double epsA = sigma0*JK/9 + sigma0*JG/3;
        maxErr = std::max(maxErr, std::fabs(eps - epsA)/epsA);
        if (print && step % 25 == 0) std::printf("    t=%5.2f  eps=%.5f  analytic=%.5f\n", t, eps, epsA);
    }
    return maxErr;
}

int main()
{
    const double Einf = 0.45, nu = 0.45, EM = 0.35, tauM = 4.0;
    std::printf("1) Uniaxial creep, SLS (no flow), 2%% strain, one linear solve per step:\n");
    double e50 = creep(Einf, nu, EM, tauM, tauM/50, 6*tauM, 1, false);
    double e100 = creep(Einf, nu, EM, tauM, tauM/100, 6*tauM, 1, false);
    std::printf("   max rel. error vs analytic: dt=tauM/50 %.3e, dt=tauM/100 %.3e, order %.2f\n", e50, e100, std::log(e50/e100)/std::log(2.0));
    g_load = 0.001;
    double s50 = creep(Einf, nu, EM, tauM, tauM/50, 6*tauM, 1, false);
    double s100 = creep(Einf, nu, EM, tauM, tauM/100, 6*tauM, 1, false);
    std::printf("   at 0.1%% strain: dt=tauM/50 %.3e, dt=tauM/100 %.3e, order %.2f\n", s50, s100, std::log(s50/s100)/std::log(2.0));
    double e2 = creep(Einf, nu, EM, tauM, tauM/50, 6*tauM, 2, false);
    double e3 = creep(Einf, nu, EM, tauM, tauM/50, 6*tauM, 3, false);
    std::printf("2) Same, with 2 or 3 addForce calls per step: max rel. error %.3e (2 calls), %.3e (3 calls)\n", e2, e3);

    std::printf("3) Laterally confined compression F = diag(1,1,s), elastic part (G1 = 0):\n");
    {
        Sls m; makeCube(m, 1, 1.0f);
        m.G0 = float(Einf/(2*(1+nu))); m.G1 = 0; m.tau = 1; m.lambda = float(Einf*nu/((1+nu)*(1-2*nu)));
        m.init();
        const double M = m.lambda + 2*m.G0;
        std::printf("    s     nominal stress (kernel)   SVK formula   corotational linear\n");
        for (double s : {1.0, 0.9, 0.8, 0.7, 0.6, 0.577, 0.5, 0.4, 0.3, 0.2})
        {
            std::vector<float3> x = m.X, f(m.X.size(), {0,0,0});
            for (auto& p : x) p.z *= float(s);
            m.addForce(x, f, 0.01f);
            double Fz = 0;
            for (std::size_t i = 0; i < x.size(); ++i) if (m.X[i].z > 0.5f) Fz += f[i].z;
            std::printf("  %5.3f   %10.4f              %10.4f    %10.4f\n", s, -Fz, M*s*(s*s-1)/2, M*(s-1));
        }
    }

    std::printf("4) Tangent of addDForce vs finite differences of addForce (history restored):\n");
    {
        Sls m; makeCube(m, 1, 1.0f);
        m.G0 = 0.155f; m.G1 = 0.12f; m.tau = 4; m.lambda = 1.4f; m.init();
        for (auto& h : m.prev) h = 0.003f;
        std::vector<float3> x = m.X; x[7].x += 0.03f; x[5].z -= 0.02f;
        const std::vector<float> H0 = m.prev;
        std::vector<float3> f0(x.size(), {0,0,0}); m.addForce(x, f0, 0.1f);
        double err = 0, mag = 0;
        for (int j = 0; j < int(3*x.size()); ++j)
        {
            std::vector<float3> dX(x.size(), {0,0,0}), df(x.size(), {0,0,0});
            comp(dX[j/3], j%3) = 1;
            m.prev = H0; std::vector<float3> f(x.size(), {0,0,0}); m.addForce(x, f, 0.1f); // refresh F,S at x
            m.addDForce(dX, df, 1.0f, 0.1f);
            const float h = 1e-3f;
            std::vector<float3> xp = x, xm = x; comp(xp[j/3], j%3) += h; comp(xm[j/3], j%3) -= h;
            std::vector<float3> fp(x.size(), {0,0,0}), fm(x.size(), {0,0,0});
            m.prev = H0; m.addForce(xp, fp, 0.1f);
            m.prev = H0; m.addForce(xm, fm, 0.1f);
            for (std::size_t i = 0; i < x.size(); ++i) for (int k = 0; k < 3; ++k)
            {
                double fd = (double(comp(fp[i],k)) - comp(fm[i],k))/(2*h);
                err = std::max(err, std::fabs(fd - comp(df[i],k))); mag = std::max(mag, std::fabs(fd));
            }
        }
        std::printf("   max rel. difference %.3e\n", err/mag);
        // assembled blocks (addKToMatrix / buildStiffnessMatrix) vs addDForce
        { std::vector<float3> f(x.size(), {0,0,0}); m.prev = H0; m.addForce(x, f, 0.1f); }
        const float ratio = m.tau/0.1f, Geff = m.G0 + ratio/(1+ratio)*m.G1;
        double errK = 0, magK = 0;
        for (int j = 0; j < int(3*x.size()); ++j)
        {
            std::vector<float3> dX(x.size(), {0,0,0}), df(x.size(), {0,0,0});
            comp(dX[j/3], j%3) = 1;
            m.addDForce(dX, df, 1.0f, 0.1f);
            std::vector<double> dk(3*x.size(), 0.0);
            for (std::size_t e = 0; e < m.tets.size(); ++e)
            {
                int v[4] = {m.tets[e].x, m.tets[e].y, m.tets[e].z, m.tets[e].w};
                for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b)
                {
                    if (v[b] != j/3) continue;
                    double K[3][3];
                    sofa::SofaViscoElastic::cudavisco::slsElementStiffnessBlock(&m.shape[e*10], &m.F[e*9], &m.S[e*6], Geff, m.lambda, a, b, K);
                    for (int r = 0; r < 3; ++r) dk[3*v[a]+r] += -K[r][j%3];
                }
            }
            for (std::size_t i = 0; i < x.size(); ++i) for (int k = 0; k < 3; ++k)
            { errK = std::max(errK, std::fabs(dk[3*i+k] - comp(df[i],k))); magK = std::max(magK, std::fabs(dk[3*i+k])); }
        }
        std::printf("5) Assembled blocks (fixed addKToMatrix/buildStiffnessMatrix) vs addDForce: max rel. difference %.3e\n", errK/magK);
    }
    return 0;
}
