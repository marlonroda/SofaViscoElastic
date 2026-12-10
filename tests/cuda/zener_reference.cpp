// CPU reference of ZenerTetrahedronFEMForceField (cuda/), without SOFA nor GPU.
//
// It rebuilds the SofaCUDA element data (corotated rest frame, scaled stiffness,
// J/bx) exactly like CudaTetrahedronFEMForceField::reinit/setE, then evaluates
// the elastic force of SofaCUDA plus the Zener correction with the very same
// functions (ZenerMath.h) that the CUDA kernels call. Tests:
//   1. pure shear relaxation, held strain: discrete recurrence and exact solution
//   2. same with flow: against an RK4 solution of the material ODEs
//   3. uniaxial creep under constant load, Newton solve with the algorithmic
//      tangent: against the analytic creep compliance, and first order convergence
//   4. objectivity: rigid rotation of a crept state rotates the forces
//   5. tangent: extra stress derivative vs finite differences, symmetry of K
//   6. kernel path: the CUDA kernel bodies (ZenerKernelBody.h) on SofaCUDA's SoA
//      buffers, several blocks, stride 3 and 4, against the reference above
// Build: g++ -O2 -std=c++17 -I../../src zener_reference.cpp -o zener_reference
#include <SofaViscoElastic/cuda/ZenerMath.h>
#include <SofaViscoElastic/cuda/ZenerKernelBody.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <string>

using namespace sofacudazener;

template<class real> using V3 = std::array<real,3>;
template<class real> V3<real> sub(const V3<real>& a, const V3<real>& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
template<class real> V3<real> cross(const V3<real>& a, const V3<real>& b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
template<class real> real dot(const V3<real>& a, const V3<real>& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
template<class real> real norm(const V3<real>& a) { return std::sqrt(dot(a,a)); }

struct Material { double Einf, nu, EM, tauM, tauF; };

template<class real>
struct Model
{
    std::vector<V3<real>> X;               // rest positions
    std::vector<std::array<int,4>> tets;
    // SofaCUDA element data
    std::vector<real> bx, cx, cy, dx, dy, dz, gamma, mu2, Jbx, Jby, Jbz;
    // Zener data
    std::vector<real> r, itm, itf;
    std::vector<std::array<real,6>> ev, ef;
    std::vector<std::array<real,9>> Rt;    // last rotations (as stored in data.state)
    double lambda = 0, mu = 0;

    // Corotated frame as in SofaCUDA calcForce / CPU computeRotationLarge
    static std::array<real,9> frame(const V3<real>& A, const V3<real>& B, const V3<real>& C)
    {
        V3<real> b = sub(B, A), c = sub(C, A);
        real n = norm(b);
        V3<real> x = {b[0]/n, b[1]/n, b[2]/n};
        V3<real> z = cross(b, c);
        V3<real> y = cross(z, b);
        real ny = norm(y), nz = norm(z);
        return {x[0], x[1], x[2], y[0]/ny, y[1]/ny, y[2]/ny, z[0]/nz, z[1]/nz, z[2]/nz};
    }
    static V3<real> toLocal(const std::array<real,9>& R, const V3<real>& v)
    { return {R[0]*v[0]+R[1]*v[1]+R[2]*v[2], R[3]*v[0]+R[4]*v[1]+R[5]*v[2], R[6]*v[0]+R[7]*v[1]+R[8]*v[2]}; }
    static V3<real> toWorld(const std::array<real,9>& R, const real p[3])
    { return {R[0]*p[0]+R[3]*p[1]+R[6]*p[2], R[1]*p[0]+R[4]*p[1]+R[7]*p[2], R[2]*p[0]+R[5]*p[1]+R[8]*p[2]}; }

    void init(const Material& m)
    {
        const std::size_t n = tets.size();
        bx.resize(n); cx.resize(n); cy.resize(n); dx.resize(n); dy.resize(n); dz.resize(n);
        gamma.resize(n); mu2.resize(n); Jbx.resize(n); Jby.resize(n); Jbz.resize(n);
        r.assign(n, 0); itm.assign(n, 0); itf.assign(n, 0);
        ev.assign(n, {}); ef.assign(n, {}); Rt.resize(n);
        lambda = m.Einf*m.nu/((1+m.nu)*(1-2*m.nu));
        mu = m.Einf/(2*(1+m.nu));
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& t = tets[i];
            const V3<real>& A = X[t[0]]; const V3<real>& B = X[t[1]];
            const V3<real>& C = X[t[2]]; const V3<real>& D = X[t[3]];
            auto R = frame(A, B, C);
            V3<real> b = toLocal(R, sub(B,A)), c = toLocal(R, sub(C,A)), d = toLocal(R, sub(D,A));
            bx[i] = b[0]; cx[i] = c[0]; cy[i] = c[1]; dx[i] = d[0]; dy[i] = d[1]; dz[i] = d[2];
            const double vol = std::fabs(dot(sub(B,A), cross(sub(C,A), sub(D,A)))) / 6.0;
            const double bx2 = double(bx[i])*bx[i];
            gamma[i] = real(lambda/(36*vol)*bx2);           // K[0][1]*bx^2
            mu2[i]   = real(2*mu/(36*vol)*bx2);             // 2*K[3][3]*bx^2
            Jbx[i] = (cy[i]*dz[i])/bx[i];
            Jby[i] = (-cx[i]*dz[i])/bx[i];
            Jbz[i] = (cx[i]*dy[i] - cy[i]*dx[i])/bx[i];
            if (m.EM > 0) { r[i] = real(m.EM/m.Einf); itm[i] = real(1/m.tauM); }
            if (m.tauF > 0) itf[i] = real(1/m.tauF);
            Rt[i] = R;
        }
    }

    // f += internal force at x (SofaCUDA elastic + Zener extra). dtUpdate > 0 closes the previous step.
    void addForce(const std::vector<V3<real>>& x, std::vector<V3<real>>& f, real dt, real dtUpdate, bool elastic = true)
    {
        for (std::size_t i = 0; i < tets.size(); ++i)
        {
            const auto& t = tets[i];
            const V3<real>& A = x[t[0]];
            auto R = frame(A, x[t[1]], x[t[2]]);
            Rt[i] = R;
            V3<real> b = toLocal(R, sub(x[t[1]],A)), c = toLocal(R, sub(x[t[2]],A)), d = toLocal(R, sub(x[t[3]],A));
            real uB[3] = {b[0]-bx[i], b[1], b[2]};
            real uC[3] = {c[0]-cx[i], c[1]-cy[i], c[2]};
            real uD[3] = {d[0]-dx[i], d[1]-dy[i], d[2]-dz[i]};
            real e[6];
            zenerStrain(Jbx[i], Jby[i], Jbz[i], cy[i], dy[i], dz[i], uB, uC, uD, e);
            if (dtUpdate > 0 && (r[i] != 0 || itf[i] != 0))
                zenerUpdateHistory(r[i], dtUpdate*itm[i], dtUpdate*itf[i], e, ev[i].data(), ef[i].data());
            real S[6] = {0,0,0,0,0,0}, Sx[6];
            if (elastic) zenerElasticStress(gamma[i], mu2[i], e, S);
            if (r[i] != 0 || itf[i] != 0)
            {
                zenerExtraStress(mu2[i], r[i], zenerGamma(dt, itm[i]), e, ev[i].data(), ef[i].data(), Sx);
                for (int k = 0; k < 6; ++k) S[k] += Sx[k];
            }
            real lB[3], lC[3], lD[3];
            zenerNodalForces(Jbx[i], Jby[i], Jbz[i], cy[i], dy[i], dz[i], S, lB, lC, lD);
            V3<real> wB = toWorld(R, lB), wC = toWorld(R, lC), wD = toWorld(R, lD);
            for (int k = 0; k < 3; ++k)
            {
                f[t[0]][k] += wB[k] + wC[k] + wD[k];
                f[t[1]][k] -= wB[k];
                f[t[2]][k] -= wC[k];
                f[t[3]][k] -= wD[k];
            }
        }
    }

    // df += factor * df/dx . dX, rotations of the last addForce (as on the GPU)
    void addDForce(const std::vector<V3<real>>& dX, std::vector<V3<real>>& df, real dt, real factor)
    {
        for (std::size_t i = 0; i < tets.size(); ++i)
        {
            const auto& t = tets[i];
            const auto& R = Rt[i];
            V3<real> b = toLocal(R, sub(dX[t[1]],dX[t[0]])), c = toLocal(R, sub(dX[t[2]],dX[t[0]])), d = toLocal(R, sub(dX[t[3]],dX[t[0]]));
            real uB[3] = {b[0],b[1],b[2]}, uC[3] = {c[0],c[1],c[2]}, uD[3] = {d[0],d[1],d[2]};
            real de[6], S[6], Sx[6];
            zenerStrain(Jbx[i], Jby[i], Jbz[i], cy[i], dy[i], dz[i], uB, uC, uD, de);
            zenerElasticStress(gamma[i]*factor, mu2[i]*factor, de, S);
            if (r[i] != 0)
            {
                zenerExtraDStress(mu2[i]*factor, r[i], zenerGamma(dt, itm[i]), de, Sx);
                for (int k = 0; k < 6; ++k) S[k] += Sx[k];
            }
            real lB[3], lC[3], lD[3];
            zenerNodalForces(Jbx[i], Jby[i], Jbz[i], cy[i], dy[i], dz[i], S, lB, lC, lD);
            V3<real> wB = toWorld(R, lB), wC = toWorld(R, lC), wD = toWorld(R, lD);
            for (int k = 0; k < 3; ++k)
            {
                df[t[0]][k] += wB[k] + wC[k] + wD[k];
                df[t[1]][k] -= wB[k];
                df[t[2]][k] -= wC[k];
                df[t[3]][k] -= wD[k];
            }
        }
    }
};

// Cube [0,L]^3 with n^3 hexahedra, 6 tetrahedra each (Kuhn split, conforming)
template<class real>
void makeCube(Model<real>& m, int n, double L)
{
    auto id = [n](int i, int j, int k) { return i + (n+1)*(j + (n+1)*k); };
    m.X.resize((n+1)*(n+1)*(n+1));
    for (int k = 0; k <= n; ++k) for (int j = 0; j <= n; ++j) for (int i = 0; i <= n; ++i)
        m.X[id(i,j,k)] = {real(L*i/n), real(L*j/n), real(L*k/n)};
    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    for (int k = 0; k < n; ++k) for (int j = 0; j < n; ++j) for (int i = 0; i < n; ++i)
        for (auto& p : perms)
        {
            int c[3] = {0,0,0};
            std::array<int,4> t;
            t[0] = id(i,j,k);
            for (int s = 0; s < 3; ++s) { c[p[s]] = 1; t[s+1] = id(i+c[0], j+c[1], k+c[2]); }
            m.tets.push_back(t);
        }
}

// dense LU solve, small systems only
static bool solveDense(std::vector<double>& A, std::vector<double>& b, int n)
{
    for (int c = 0; c < n; ++c)
    {
        int p = c;
        for (int i = c+1; i < n; ++i) if (std::fabs(A[i*n+c]) > std::fabs(A[p*n+c])) p = i;
        if (std::fabs(A[p*n+c]) < 1e-300) return false;
        if (p != c) { for (int j = 0; j < n; ++j) std::swap(A[c*n+j], A[p*n+j]); std::swap(b[c], b[p]); }
        for (int i = c+1; i < n; ++i)
        {
            double f = A[i*n+c] / A[c*n+c];
            if (f == 0) continue;
            for (int j = c; j < n; ++j) A[i*n+j] -= f*A[c*n+j];
            b[i] -= f*b[c];
        }
    }
    for (int i = n-1; i >= 0; --i)
    {
        double s = b[i];
        for (int j = i+1; j < n; ++j) s -= A[i*n+j]*b[j];
        b[i] = s / A[i*n+i];
    }
    return true;
}

static int g_fail = 0;
static void check(bool ok, const char* what, double val, double tol)
{
    std::printf("  [%s] %-58s %.3e (tol %.1e)\n", ok ? "ok" : "FAIL", what, val, tol);
    if (!ok) ++g_fail;
}

template<class real>
void runAll(const char* tag, const Material& mat, bool writeCsv)
{
    const double L = 10.0;
    std::printf("=== %s ===\n", tag);
    const double muInf = mat.Einf/(2*(1+mat.nu)), muM = mat.EM/(2*(1+mat.nu));
    const double K = mat.Einf/(3*(1-2*mat.nu));
    const double relTol = std::is_same<real,float>::value ? 2e-4 : 1e-9;

    // ---------- 1. pure shear relaxation, held strain, no flow ----------
    {
        Model<real> m; makeCube(m, 2, L);
        Material mm = mat; mm.tauF = 0;
        m.init(mm);
        const double g0 = 0.01, dt = mat.tauM/50;
        std::vector<V3<real>> x(m.X.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = {real(m.X[i][0] + 0.5*g0*m.X[i][1]), real(m.X[i][1] + 0.5*g0*m.X[i][0]), m.X[i][2]};
        double maxDisc = 0, maxExact = 0;
        for (int step = 0; step < 200; ++step)
        {
            std::vector<V3<real>> f(x.size(), V3<real>{0,0,0});
            m.addForce(x, f, real(dt), step > 0 ? real(dt) : real(0));
            double Fx = 0;
            for (std::size_t i = 0; i < x.size(); ++i) if (std::fabs(m.X[i][1] - L) < 1e-9) Fx -= f[i][0];
            const double tau = Fx / (L*L);
            const double a = dt/mat.tauM;
            const double disc = muInf*g0 + muM*g0*std::pow(1+a, -(step+1));
            const double exact = muInf*g0 + muM*g0*std::exp(-(step+1)*dt/mat.tauM);
            maxDisc = std::max(maxDisc, std::fabs(tau-disc)/disc);
            maxExact = std::max(maxExact, std::fabs(tau-exact)/exact);
        }
        check(maxDisc < relTol*10, "relaxation = discrete backward Euler recurrence", maxDisc, relTol*10);
        check(maxExact < 5e-3, "relaxation vs exact exp(-t/tauM), dt = tauM/50", maxExact, 5e-3);
    }

    // ---------- 2. pure shear held strain with flow, vs RK4 of the material ODEs ----------
    {
        Model<real> m; makeCube(m, 2, L);
        m.init(mat);
        const double g0 = 0.01, dt = mat.tauM/100;
        std::vector<V3<real>> x(m.X.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = {real(m.X[i][0] + 0.5*g0*m.X[i][1]), real(m.X[i][1] + 0.5*g0*m.X[i][0]), m.X[i][2]};
        const double r = mat.EM/mat.Einf;
        double v = 0, fl = 0, t = 0, maxErr = 0;
        auto rhs = [&](double v_, double f_, double& dv, double& df) {
            dv = (g0 - f_ - v_)/mat.tauM;
            df = mat.tauF > 0 ? ((g0 - f_) + r*(g0 - f_ - v_))/mat.tauF : 0.0;
        };
        for (int step = 0; step < 1500; ++step)
        {
            std::vector<V3<real>> f(x.size(), V3<real>{0,0,0});
            m.addForce(x, f, real(dt), step > 0 ? real(dt) : real(0));
            double Fx = 0;
            for (std::size_t i = 0; i < x.size(); ++i) if (std::fabs(m.X[i][1] - L) < 1e-9) Fx -= f[i][0];
            const double tau = Fx/(L*L);
            // reference at t_{step+1}
            const int sub = 20; const double h = dt/sub;
            for (int s = 0; s < sub; ++s)
            {
                double k1v,k1f,k2v,k2f,k3v,k3f,k4v,k4f;
                rhs(v,fl,k1v,k1f); rhs(v+0.5*h*k1v, fl+0.5*h*k1f, k2v,k2f);
                rhs(v+0.5*h*k2v, fl+0.5*h*k2f, k3v,k3f); rhs(v+h*k3v, fl+h*k3f, k4v,k4f);
                v += h/6*(k1v+2*k2v+2*k3v+k4v); fl += h/6*(k1f+2*k2f+2*k3f+k4f); t += h;
            }
            const double ref = muInf*((g0 - fl) + r*(g0 - fl - v));
            maxErr = std::max(maxErr, std::fabs(tau - ref)/(muInf*g0));
        }
        check(maxErr < 1e-2, "held shear with flow vs RK4 (15 tauM), dt = tauM/100", maxErr, 1e-2);
    }

    // ---------- 3. uniaxial creep, Newton with the algorithmic tangent ----------
    auto creep = [&](double dt, double tEnd, bool csv, double& errOut, int& maxIt) {
        Model<real> m; makeCube(m, 2, L);
        m.init(mat);
        const int nn = int(m.X.size()), ndof = 3*nn;
        const double sigma0 = 0.02*mat.Einf;
        // consistent loads on the top face (z = L): area/3 per triangle vertex
        std::vector<double> fext(ndof, 0.0);
        for (auto& t : m.tets)
        {
            int top[4], c = 0;
            for (int s = 0; s < 4; ++s) if (std::fabs(m.X[t[s]][2] - L) < 1e-9) top[c++] = t[s];
            if (c == 3)
            {
                const double area = 0.5*norm(cross(sub(m.X[top[1]], m.X[top[0]]), sub(m.X[top[2]], m.X[top[0]])));
                for (int s = 0; s < 3; ++s) fext[3*top[s]+2] += sigma0*area/3;
            }
        }
        // symmetry planes x=0, y=0, z=0
        std::vector<char> fixed(ndof, 0);
        for (int i = 0; i < nn; ++i)
            for (int k = 0; k < 3; ++k) if (std::fabs(m.X[i][k]) < 1e-9) fixed[3*i+k] = 1;
        std::vector<int> freeIdx;
        for (int i = 0; i < ndof; ++i) if (!fixed[i]) freeIdx.push_back(i);
        const int nf = int(freeIdx.size());

        std::vector<V3<real>> x = m.X;
        const int nsteps = int(std::lround(tEnd/dt));
        const double r = mat.EM/mat.Einf;
        const double tc = mat.tauM*(muInf+muM)/muInf;
        double maxErr = 0; maxIt = 0;
        FILE* fp = csv ? std::fopen("creep_uniaxial.csv", "w") : nullptr;
        if (fp) std::fprintf(fp, "t,eps_sim,eps_analytic,eps_elastic_only\n");
        for (int step = 0; step < nsteps; ++step)
        {
            real dtUpd = step > 0 ? real(dt) : real(0);
            int it = 0;
            for (; it < 30; ++it)
            {
                std::vector<V3<real>> f(nn, V3<real>{0,0,0});
                m.addForce(x, f, real(dt), dtUpd);
                dtUpd = 0; // only the first evaluation of the step closes the previous one
                std::vector<double> res(nf);
                double rn = 0;
                for (int a = 0; a < nf; ++a) { int g = freeIdx[a]; res[a] = -(double(f[g/3][g%3]) + fext[g]); rn = std::max(rn, std::fabs(res[a])); }
                if (rn < sigma0*L*L*(std::is_same<real,float>::value ? 1e-5 : 1e-11)) break;
                std::vector<double> Kd(std::size_t(nf)*nf);
                for (int b = 0; b < nf; ++b)
                {
                    std::vector<V3<real>> dX(nn, V3<real>{0,0,0}), df(nn, V3<real>{0,0,0});
                    dX[freeIdx[b]/3][freeIdx[b]%3] = 1;
                    m.addDForce(dX, df, real(dt), real(1));
                    for (int a = 0; a < nf; ++a) Kd[std::size_t(a)*nf+b] = df[freeIdx[a]/3][freeIdx[a]%3];
                }
                if (!solveDense(Kd, res, nf)) { std::printf("singular\n"); break; }
                for (int a = 0; a < nf; ++a) x[freeIdx[a]/3][freeIdx[a]%3] += real(res[a]);
            }
            maxIt = std::max(maxIt, it);
            double uz = 0; int cnt = 0;
            for (int i = 0; i < nn; ++i) if (std::fabs(m.X[i][2] - L) < 1e-9) { uz += x[i][2] - m.X[i][2]; ++cnt; }
            const double eps = uz/cnt/L;
            const double tt = (step+1)*dt;
            const double JG = 1/muInf - (muM/(muInf*(muInf+muM)))*std::exp(-tt/tc) + (mat.tauF > 0 ? tt/(muInf*mat.tauF) : 0.0);
            const double epsA = sigma0/(9*K) + sigma0*JG/3;
            maxErr = std::max(maxErr, std::fabs(eps - epsA)/epsA);
            if (fp && (step % 5 == 0)) std::fprintf(fp, "%.6g,%.8g,%.8g,%.8g\n", tt, eps, epsA, sigma0/mat.Einf);
        }
        if (fp) std::fclose(fp);
        errOut = maxErr;
        (void)r;
    };
    {
        double e1, e2; int it1, it2;
        const double T = 6*mat.tauM;
        creep(mat.tauM/50, T, writeCsv, e1, it1);
        creep(mat.tauM/100, T, false, e2, it2);
        check(e1 < 2e-2, "uniaxial creep vs analytic J(t), dt = tauM/50", e1, 2e-2);
        check(e2 < 1e-2, "uniaxial creep vs analytic J(t), dt = tauM/100", e2, 1e-2);
        const double order = std::log(e1/e2)/std::log(2.0);
        check(order > 0.8 && order < 1.3, "observed convergence order in dt (expect 1)", order, 1.0);
        check(it1 <= 4, "Newton iterations per step with algorithmic tangent", double(it1), 4);
    }

    // ---------- 4. objectivity ----------
    {
        Model<real> m; makeCube(m, 2, L);
        m.init(mat);
        std::vector<V3<real>> x(m.X.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = {real(m.X[i][0]*(1+0.01) + 0.004*m.X[i][1]), real(m.X[i][1]*(1-0.005) + 0.002*m.X[i][2]), real(m.X[i][2] + 0.003*m.X[i][0]*m.X[i][1]/L)};
        const double dt = mat.tauM/20;
        for (int s = 0; s < 40; ++s) { std::vector<V3<real>> f(x.size(), V3<real>{0,0,0}); m.addForce(x, f, real(dt), s ? real(dt) : real(0)); }
        std::vector<V3<real>> f0(x.size(), V3<real>{0,0,0}), f1(x.size(), V3<real>{0,0,0});
        m.addForce(x, f0, real(dt), 0);
        const double th = 1.2, c = std::cos(th), s = std::sin(th);
        const double ax[3] = {1/std::sqrt(3.0), 1/std::sqrt(3.0), 1/std::sqrt(3.0)};
        double R[3][3];
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
            R[i][j] = (i==j ? c : 0) + (1-c)*ax[i]*ax[j];
        R[0][1] -= s*ax[2]; R[0][2] += s*ax[1]; R[1][0] += s*ax[2]; R[1][2] -= s*ax[0]; R[2][0] -= s*ax[1]; R[2][1] += s*ax[0];
        std::vector<V3<real>> xr(x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
            for (int k = 0; k < 3; ++k) xr[i][k] = real(R[k][0]*x[i][0] + R[k][1]*x[i][1] + R[k][2]*x[i][2] + 5.0);
        m.addForce(xr, f1, real(dt), 0);
        double err = 0, mag = 0;
        for (std::size_t i = 0; i < x.size(); ++i)
            for (int k = 0; k < 3; ++k)
            {
                const double rf = R[k][0]*f0[i][0] + R[k][1]*f0[i][1] + R[k][2]*f0[i][2];
                err = std::max(err, std::fabs(rf - f1[i][k]));
                mag = std::max(mag, std::fabs(rf));
            }
        check(err/mag < relTol*50, "rigid rotation + translation of a crept state", err/mag, relTol*50);
    }

    // ---------- 5. tangent ----------
    {
        const double mu2 = 1.7, rr = 0.8, g = 0.9;
        double e[6] = {0.01, -0.004, 0.002, 0.006, -0.003, 0.001}, ev0[6] = {0.001, -0.0005, -0.0005, 0.002, 0, 0.001}, ef0[6] = {0};
        double S0[6], S1[6], dS[6], de[6];
        zenerExtraStress(mu2, rr, g, e, ev0, ef0, S0);
        double err = 0;
        for (int j = 0; j < 6; ++j)
        {
            for (int k = 0; k < 6; ++k) de[k] = (k == j) ? 1.0 : 0.0;
            zenerExtraDStress(mu2, rr, g, de, dS);
            double e2[6]; std::copy(e, e+6, e2); e2[j] += 1e-6;
            zenerExtraStress(mu2, rr, g, e2, ev0, ef0, S1);
            for (int k = 0; k < 6; ++k) err = std::max(err, std::fabs((S1[k]-S0[k])/1e-6 - dS[k]));
        }
        check(err < 1e-6, "extra stress tangent vs finite differences", err, 1e-6);

        Model<real> m; makeCube(m, 1, L); m.init(mat);
        std::vector<V3<real>> x = m.X; x[7][0] += real(0.05);
        std::vector<V3<real>> f(x.size(), V3<real>{0,0,0});
        m.addForce(x, f, real(0.1), 0);
        const int nd = 3*int(x.size());
        std::vector<double> Km(std::size_t(nd)*nd);
        for (int b = 0; b < nd; ++b)
        {
            std::vector<V3<real>> dX(x.size(), V3<real>{0,0,0}), df(x.size(), V3<real>{0,0,0});
            dX[b/3][b%3] = 1;
            m.addDForce(dX, df, real(0.1), real(1));
            for (int a = 0; a < nd; ++a) Km[std::size_t(a)*nd+b] = df[a/3][a%3];
        }
        double asym = 0, kmax = 0;
        for (int a = 0; a < nd; ++a) for (int b = 0; b < nd; ++b)
        { asym = std::max(asym, std::fabs(Km[a*nd+b] - Km[b*nd+a])); kmax = std::max(kmax, std::fabs(Km[a*nd+b])); }
        check(asym/kmax < relTol*10, "assembled tangent is symmetric", asym/kmax, relTol*10);
    }

    // ---------- 6. kernel bodies on SofaCUDA-like SoA buffers ----------
    for (int stride : {3, 4})
    {
        constexpr int BS = 64;
        Model<real> ref; makeCube(ref, 3, L); ref.init(mat);       // 162 tets = 3 blocks
        Model<real> el;  makeCube(el, 3, L);  el.init(mat);        // elastic part only (SofaCUDA)
        const int ne = int(ref.tets.size()), nb = (ne + BS - 1)/BS, nn = int(ref.X.size());
        std::vector<ZenerGPUElement<real,BS>> elems(nb);
        std::memset(elems.data(), 0, elems.size()*sizeof(elems[0]));
        std::vector<real> params(std::size_t(nb)*ZENER_NPARAM*BS, 0), hist(std::size_t(nb)*ZENER_NHIST*BS, 0), rot(std::size_t(nb)*9*BS, 0);
        for (int i = 0; i < ne; ++i)
        {
            auto& E = elems[i/BS]; const int t = i%BS;
            E.ia[t] = ref.tets[i][0]; E.ib[t] = ref.tets[i][1]; E.ic[t] = ref.tets[i][2]; E.id[t] = ref.tets[i][3];
            E.bx[t] = ref.bx[i]; E.cx[t] = ref.cx[i]; E.cy[t] = ref.cy[i]; E.dx[t] = ref.dx[i]; E.dy[t] = ref.dy[i]; E.dz[t] = ref.dz[i];
            E.gamma_bx2[t] = ref.gamma[i]; E.mu2_bx2[t] = ref.mu2[i];
            E.Jbx_bx[t] = ref.Jbx[i]; E.Jby_bx[t] = ref.Jby[i]; E.Jbz_bx[t] = ref.Jbz[i];
            real* P = params.data() + (i/BS)*ZENER_NPARAM*BS + t;
            P[0] = ref.r[i]; P[BS] = ref.itm[i]; P[2*BS] = ref.itf[i];
        }
        for (auto& v : el.r) v = 0;
        for (auto& v : el.itf) v = 0;
        struct HostAdd { void operator()(real* p, real v) const { *p += v; } };
        const double dt = mat.tauM/25;
        double errF = 0, errD = 0, magF = 0, magD = 0;
        for (int step = 0; step < 60; ++step)
        {
            std::vector<V3<real>> x(nn);
            const double s = 0.02*std::min(1.0, step/10.0);
            for (int i = 0; i < nn; ++i)
                x[i] = {real(ref.X[i][0]*(1+s) + 0.3*s*ref.X[i][2]), real(ref.X[i][1]*(1-0.4*s)), real(ref.X[i][2]*(1-0.4*s) + 0.2*s*ref.X[i][0])};
            const real dtUpd = step ? real(dt) : real(0);
            std::vector<V3<real>> fr(nn, V3<real>{0,0,0}), fe(nn, V3<real>{0,0,0});
            ref.addForce(x, fr, real(dt), dtUpd);
            el.addForce(x, fe, real(dt), 0);                    // SofaCUDA elastic force and rotations
            for (int i = 0; i < ne; ++i)                         // data.state, AoS per block
                for (int k = 0; k < 9; ++k) rot[(i/BS)*9*BS + k*BS + i%BS] = el.Rt[i][k];
            std::vector<real> xs(std::size_t(nn)*stride, real(7)), fs(std::size_t(nn)*stride, 0);
            for (int i = 0; i < nn; ++i) for (int k = 0; k < 3; ++k) { xs[i*stride+k] = x[i][k]; fs[i*stride+k] = fe[i][k]; }
            for (int i = 0; i < ne; ++i)
                zenerElementAddForce<real,BS>(i/BS, i%BS, elems.data(), rot.data(), params.data(), hist.data(),
                                              fs.data(), xs.data(), stride, real(dt), dtUpd, HostAdd());
            for (int i = 0; i < nn; ++i) for (int k = 0; k < 3; ++k)
            { errF = std::max(errF, std::fabs(double(fs[i*stride+k]) - fr[i][k])); magF = std::max(magF, std::fabs(double(fr[i][k]))); }
            // tangent with a random direction
            std::vector<V3<real>> dX(nn), dr(nn, V3<real>{0,0,0}), de(nn, V3<real>{0,0,0});
            for (int i = 0; i < nn; ++i) dX[i] = {real(std::sin(1.3*i+step)), real(std::cos(0.7*i)), real(std::sin(0.31*i*i))};
            ref.addDForce(dX, dr, real(dt), real(-0.3));
            el.addDForce(dX, de, real(dt), real(-0.3));
            std::vector<real> dxs(std::size_t(nn)*stride, real(9)), dfs(std::size_t(nn)*stride, 0);
            for (int i = 0; i < nn; ++i) for (int k = 0; k < 3; ++k) { dxs[i*stride+k] = dX[i][k]; dfs[i*stride+k] = de[i][k]; }
            for (int i = 0; i < ne; ++i)
                zenerElementAddDForce<real,BS>(i/BS, i%BS, elems.data(), rot.data(), params.data(),
                                               dfs.data(), dxs.data(), stride, real(dt), real(-0.3), HostAdd());
            for (int i = 0; i < nn; ++i) for (int k = 0; k < 3; ++k)
            { errD = std::max(errD, std::fabs(double(dfs[i*stride+k]) - dr[i][k])); magD = std::max(magD, std::fabs(double(dr[i][k]))); }
        }
        const std::string w1 = "kernel body addForce == reference, stride " + std::to_string(stride);
        const std::string w2 = "kernel body addDForce == reference, stride " + std::to_string(stride);
        check(errF/magF < relTol*50, w1.c_str(), errF/magF, relTol*50);
        check(errD/magD < relTol*50, w2.c_str(), errD/magD, relTol*50);
    }

}

int main()
{
    // ooplasm like parameters (kPa, s, um): E_inf, nu, E_M, tau_M, tau_F
    const Material mat = {0.45, 0.45, 0.35, 4.0, 90.0};
    runAll<double>("double, ooplasm parameters", mat, true);
    runAll<float>("float (as on the GPU), ooplasm parameters", mat, false);
    const Material zona = {3.9, 0.45, 1.5, 8.9, 0.0};
    runAll<float>("float, zona parameters (no flow)", zona, false);
    std::printf("%s (%d failures)\n", g_fail ? "SOME TESTS FAILED" : "ALL TESTS PASSED", g_fail);
    return g_fail ? 1 : 0;
}
