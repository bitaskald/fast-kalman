#pragma once

// dynamic.hpp
//
// Runtime-sized C++ Kalman filter implementations. Pair with the templated
// implementations in kalman.hpp:
//
//   * The templated classes (kalman::LinearKalmanFilter<NX, NZ>,
//     LinearKalmanFilterBank<NX, NZ>, AdaptiveKalmanFilter<NX, NZ>) stay
//     in kalman.hpp. They're the fast path; their bindings get instantiated
//     only at the nine Tier 1 + Tier 2 (NX, NZ) pairs that real workloads
//     actually use: (1,1), (2,1), (3,1), (4,2), (4,4), (6,2), (6,3), (8,4),
//     (8,8).
//
//   * Everything outside those nine — every other (NX, NZ) pair for the
//     linear-family filters, plus every dimension of the callback-driven
//     filters (Extended, Iterated Extended, Unscented, Ensemble) — uses the
//     runtime-sized classes defined here. They store their state in
//     std::vector<double>, do the matrix math with simple unoptimized loops,
//     and take callbacks as ordinary C++ template parameters so the nanobind
//     bindings can pass any nb::callable through.
//
// Why two implementations instead of one runtime-sized version everywhere:
// the nine fast-path pairs are the ones that actually run tight loops in
// finance and tracking workloads, where each microsecond per tick matters and
// the compiler's ability to fully unroll, vectorize, and inline templated
// matmuls of fixed-size 2x2 / 8x8 etc. is the headline performance win. The
// runtime-sized implementations here are unavoidably slower (heap allocation,
// runtime-loop bounds, no SIMD vectorization across NX) but the price is
// invisible for the callback filters because the per-iteration Python
// callback dominates, and tolerable for the non-canonical linear shapes
// because nobody runs a 5x3 LinearKF at 1 GHz.
//
// The math algorithms here match kalman.hpp exactly so the dynamic and
// templated paths produce the same numerical results to within roundoff.

#include <kalman/kalman.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace kalman {

// -- Runtime-sized matrix and vector primitives -------------------------------

// Row-major dense matrix with runtime dimensions. Designed to be cheap to
// construct (one std::vector allocation) and to compose with the math
// routines below by value.
class DynMat {
public:
    DynMat() noexcept : r_(0), c_(0) {}
    DynMat(std::size_t r, std::size_t c) : r_(r), c_(c), a_(r * c, 0.0) {}

    [[nodiscard]] std::size_t rows() const noexcept { return r_; }
    [[nodiscard]] std::size_t cols() const noexcept { return c_; }
    [[nodiscard]] std::size_t size() const noexcept { return a_.size(); }
    [[nodiscard]] double* data() noexcept { return a_.data(); }
    [[nodiscard]] const double* data() const noexcept { return a_.data(); }

    [[nodiscard]] double& operator()(std::size_t i, std::size_t j) noexcept {
        return a_[i * c_ + j];
    }
    [[nodiscard]] double operator()(std::size_t i, std::size_t j) const noexcept {
        return a_[i * c_ + j];
    }

    void fill(double v) noexcept {
        for (auto& x : a_) x = v;
    }

    static DynMat identity(std::size_t n) {
        DynMat out(n, n);
        for (std::size_t i = 0; i < n; ++i) out(i, i) = 1.0;
        return out;
    }

private:
    std::size_t r_, c_;
    std::vector<double> a_;
};

class DynVec {
public:
    DynVec() = default;
    explicit DynVec(std::size_t n) : a_(n, 0.0) {}

    [[nodiscard]] std::size_t size() const noexcept { return a_.size(); }
    [[nodiscard]] double* data() noexcept { return a_.data(); }
    [[nodiscard]] const double* data() const noexcept { return a_.data(); }

    [[nodiscard]] double& operator[](std::size_t i) noexcept { return a_[i]; }
    [[nodiscard]] double operator[](std::size_t i) const noexcept { return a_[i]; }

private:
    std::vector<double> a_;
};

// Result reported by every correct() call. The runtime version mirrors
// the templated kalman::UpdateStats<NX, NZ> exactly so call sites can
// transcribe results between the two without reshaping.
struct DynUpdateStats {
    DynVec innovation;
    DynMat S;
    DynMat K;
    double nis = 0.0;
    bool ok = true;
};

// -- Free-function matrix math ------------------------------------------------
//
// Implementations are deliberately straightforward (one allocation per result
// + naive three-loop matmul). Performance is bounded below by the Python
// callback in every place these are called from a binding, so the constant
// factor here is invisible at runtime.

inline DynMat operator+(const DynMat& a, const DynMat& b) {
    DynMat out(a.rows(), a.cols());
    for (std::size_t i = 0; i < a.size(); ++i) out.data()[i] = a.data()[i] + b.data()[i];
    return out;
}

inline DynMat operator-(const DynMat& a, const DynMat& b) {
    DynMat out(a.rows(), a.cols());
    for (std::size_t i = 0; i < a.size(); ++i) out.data()[i] = a.data()[i] - b.data()[i];
    return out;
}

inline DynVec operator+(const DynVec& a, const DynVec& b) {
    DynVec out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
    return out;
}

inline DynVec operator-(const DynVec& a, const DynVec& b) {
    DynVec out(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] - b[i];
    return out;
}

inline DynMat operator*(const DynMat& a, double s) {
    DynMat out(a.rows(), a.cols());
    for (std::size_t i = 0; i < a.size(); ++i) out.data()[i] = a.data()[i] * s;
    return out;
}

inline DynMat operator*(const DynMat& a, const DynMat& b) {
    DynMat out(a.rows(), b.cols());
    // r-k-c loop order so the inner loop is unit-stride on b and out.
    for (std::size_t i = 0; i < a.rows(); ++i) {
        for (std::size_t k = 0; k < a.cols(); ++k) {
            const double aik = a(i, k);
            for (std::size_t j = 0; j < b.cols(); ++j) {
                out(i, j) += aik * b(k, j);
            }
        }
    }
    return out;
}

inline DynVec operator*(const DynMat& a, const DynVec& v) {
    DynVec out(a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < a.cols(); ++j) s += a(i, j) * v[j];
        out[i] = s;
    }
    return out;
}

inline DynMat transpose(const DynMat& a) {
    DynMat out(a.cols(), a.rows());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < a.cols(); ++j) out(j, i) = a(i, j);
    return out;
}

inline DynMat outer(const DynVec& a, const DynVec& b) {
    DynMat out(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i)
        for (std::size_t j = 0; j < b.size(); ++j) out(i, j) = a[i] * b[j];
    return out;
}

inline double dot(const DynVec& a, const DynVec& b) noexcept {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline void symmetrize(DynMat& x) noexcept {
    for (std::size_t i = 0; i < x.rows(); ++i)
        for (std::size_t j = i + 1; j < x.cols(); ++j) {
            const double v = 0.5 * (x(i, j) + x(j, i));
            x(i, j) = v;
            x(j, i) = v;
        }
}

inline void floor_diagonal(DynMat& x, Scalar floor = kDefaultVarianceFloor) noexcept {
    for (std::size_t i = 0; i < x.rows(); ++i) {
        x(i, i) = (x(i, i) >= floor) ? x(i, i) : floor;
    }
}

// Gauss-Jordan inverse with partial pivoting. Returns false (and leaves out
// undefined) when the matrix is singular or near-singular. Matches the small-N
// inverse path in kalman.hpp for the matrices these filters produce.
inline bool inverse(const DynMat& a, DynMat& out, Scalar eps = kDefaultEps) {
    const std::size_t n = a.rows();
    DynMat aug(n, 2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) aug(i, j) = a(i, j);
        aug(i, n + i) = 1.0;
    }
    for (std::size_t i = 0; i < n; ++i) {
        // Pivot selection: largest |a(j, i)| for j in [i, n).
        std::size_t piv = i;
        double best = std::abs(aug(i, i));
        for (std::size_t j = i + 1; j < n; ++j) {
            const double v = std::abs(aug(j, i));
            if (v > best) { best = v; piv = j; }
        }
        if (best <= eps) return false;
        if (piv != i) {
            for (std::size_t k = 0; k < 2 * n; ++k) std::swap(aug(i, k), aug(piv, k));
        }
        const double inv = 1.0 / aug(i, i);
        for (std::size_t k = 0; k < 2 * n; ++k) aug(i, k) *= inv;
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double f = aug(j, i);
            if (f == 0.0) continue;
            for (std::size_t k = 0; k < 2 * n; ++k) aug(j, k) -= f * aug(i, k);
        }
    }
    out = DynMat(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) out(i, j) = aug(i, n + j);
    return true;
}

// Lower-triangular Cholesky factor of x (x symmetric positive definite),
// with diagonal jitter added on failure. Matches the templated cholesky_lower
// in kalman.hpp.
inline bool cholesky_lower(const DynMat& x, DynMat& L, Scalar jitter = kDefaultJitter) {
    const std::size_t n = x.rows();
    DynMat work = x;
    Scalar extra = 0.0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        L = DynMat(n, n);
        bool failed = false;
        for (std::size_t i = 0; i < n && !failed; ++i) {
            for (std::size_t j = 0; j <= i && !failed; ++j) {
                double s = work(i, j);
                for (std::size_t k = 0; k < j; ++k) s -= L(i, k) * L(j, k);
                if (i == j) {
                    if (s <= 0.0) { failed = true; break; }
                    L(i, i) = std::sqrt(s);
                } else {
                    L(i, j) = s / L(j, j);
                }
            }
        }
        if (!failed) return true;
        // Add jitter to the diagonal and retry.
        extra = (extra == 0.0) ? jitter : extra * 10.0;
        for (std::size_t i = 0; i < n; ++i) work(i, i) = x(i, i) + extra;
    }
    return false;
}

// -- Shared linear-correction primitive --------------------------------------
//
// This is the runtime-sized analogue of kalman::linear_correct_with_innovation.
// Each runtime filter that uses a linear update (DynLinearKalmanFilter,
// DynExtendedKalmanFilter, DynIteratedExtendedKalmanFilter) routes through
// this so the math is in one place.
inline DynUpdateStats dyn_linear_correct_with_innovation(
    DynVec& x,
    DynMat& P,
    const DynVec& innovation,
    const DynMat& H,
    const DynMat& R,
    Scalar eps = kDefaultEps) {
    DynUpdateStats stats;
    stats.innovation = innovation;
    const std::size_t nz = innovation.size();

    DynMat PHt = P * transpose(H);
    stats.S = H * PHt + R;
    symmetrize(stats.S);

    DynMat Sinv(nz, nz);
    if (!inverse(stats.S, Sinv, eps)) {
        // Same jitter-retry strategy as the templated path.
        for (std::size_t i = 0; i < nz; ++i) stats.S(i, i) += kDefaultJitter;
        if (!inverse(stats.S, Sinv, eps)) {
            stats.ok = false;
            return stats;
        }
    }

    stats.K = PHt * Sinv;

    // x += K * innovation
    const DynVec dx = stats.K * innovation;
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += dx[i];

    // Standard form: P -= K * (H * P).
    const DynMat HP = H * P;
    P = P - stats.K * HP;
    symmetrize(P);
    floor_diagonal(P);

    stats.nis = dot(innovation, Sinv * innovation);
    stats.ok = true;
    return stats;
}

// -- Runtime-sized Linear Kalman Filter ---------------------------------------
//
// Same algorithm as the templated kalman::LinearKalmanFilter<NX, NZ>, just
// with runtime sizes. The Python factory dispatches to this whenever the
// requested (NX, NZ) pair isn't on the nine-pair fast list.
class DynLinearKalmanFilter {
public:
    std::size_t nx;
    std::size_t nz;
    DynVec x;
    DynMat P;
    DynMat F;
    DynMat Q;
    DynMat H;
    DynMat R;
    DynUpdateStats last;

    DynLinearKalmanFilter(std::size_t nx_, std::size_t nz_)
        : nx(nx_),
          nz(nz_),
          x(nx_),
          P(DynMat::identity(nx_)),
          F(DynMat::identity(nx_)),
          Q(nx_, nx_),
          H(nz_, nx_),
          R(DynMat::identity(nz_)) {}

    void predict() {
        x = F * x;
        const DynMat FP = F * P;
        P = FP * transpose(F) + Q;
        symmetrize(P);
        floor_diagonal(P);
    }

    DynUpdateStats correct(const DynVec& z, Scalar eps = kDefaultEps) {
        const DynVec innovation = z - H * x;
        last = dyn_linear_correct_with_innovation(x, P, innovation, H, R, eps);
        return last;
    }

    DynUpdateStats update(const DynVec& z, Scalar eps = kDefaultEps) {
        predict();
        return correct(z, eps);
    }
};

// -- Runtime-sized Adaptive Kalman Filter -------------------------------------

struct DynAdaptiveOptions {
    Scalar forgetting = 0.98;
    Scalar min_variance = 1.0e-12;
    bool adapt_R = true;
    bool diagonal_R_only = true;
    bool adapt_Q_from_state_correction = false;
};

class DynAdaptiveKalmanFilter {
public:
    DynLinearKalmanFilter kf;
    DynAdaptiveOptions options;
    DynMat innovation_covariance_ema;  // (nz, nz)
    bool initialized = false;
    DynUpdateStats last;

    DynAdaptiveKalmanFilter(std::size_t nx, std::size_t nz)
        : kf(nx, nz), innovation_covariance_ema(nz, nz) {}

    void predict() { kf.predict(); }

    DynUpdateStats correct(const DynVec& z, Scalar eps = kDefaultEps) {
        const std::size_t nz = kf.nz;
        // Mirrors the templated AdaptiveKalmanFilter::correct logic.
        DynVec innovation = z - kf.H * kf.x;
        DynMat PHt = kf.P * transpose(kf.H);
        DynMat predicted_meas_cov = kf.H * PHt;
        symmetrize(predicted_meas_cov);

        DynMat yyT = outer(innovation, innovation);
        const Scalar f = std::clamp(options.forgetting, Scalar{0.0}, Scalar{1.0});
        if (!initialized) {
            innovation_covariance_ema = yyT;
            initialized = true;
        } else {
            for (std::size_t i = 0; i < nz; ++i)
                for (std::size_t j = 0; j < nz; ++j)
                    innovation_covariance_ema(i, j) =
                        f * innovation_covariance_ema(i, j) + (1.0 - f) * yyT(i, j);
        }

        DynMat candidate_R = innovation_covariance_ema - predicted_meas_cov;
        if (options.diagonal_R_only) {
            DynMat diag(nz, nz);
            for (std::size_t i = 0; i < nz; ++i) diag(i, i) = candidate_R(i, i);
            candidate_R = diag;
        }
        floor_diagonal(candidate_R, options.min_variance);
        if (options.adapt_R) {
            kf.R = candidate_R;
        } else {
            floor_diagonal(kf.R, options.min_variance);
        }

        last = dyn_linear_correct_with_innovation(kf.x, kf.P, innovation, kf.H, kf.R, eps);
        return last;
    }

    DynUpdateStats update(const DynVec& z, Scalar eps = kDefaultEps) {
        predict();
        return correct(z, eps);
    }
};

// -- Runtime-sized Linear Filter Bank ----------------------------------------
//
// SoA storage with K as the inner stride (matches the templated bank in
// bank.hpp), but every algorithmic dimension is runtime. We lose the
// compile-time inner unrolling the templated bank gets, but the K-inner loop
// is still a good shape for the compiler's autovectorizer.
class DynLinearKalmanFilterBank {
public:
    std::size_t nx;
    std::size_t nz;
    std::size_t K;
    DynMat F;
    DynMat Q;
    DynMat H;
    // Per-symbol SoA buffers indexed [field * K + k] for x; [(i*nx + j)*K + k]
    // for P; [(i*nz + j)*K + k] for R.
    std::vector<double> x_data;
    std::vector<double> P_data;
    std::vector<double> R_data;

    DynLinearKalmanFilterBank(std::size_t nx_, std::size_t nz_, std::size_t K_)
        : nx(nx_),
          nz(nz_),
          K(K_),
          F(DynMat::identity(nx_)),
          Q(nx_, nx_),
          H(nz_, nx_),
          x_data(nx_ * K_, 0.0),
          P_data(nx_ * nx_ * K_, 0.0),
          R_data(nz_ * nz_ * K_, 0.0) {
        for (std::size_t i = 0; i < nx_; ++i) {
            double* diag = &P_data[(i * nx_ + i) * K_];
            for (std::size_t k = 0; k < K_; ++k) diag[k] = 1.0;
        }
        for (std::size_t i = 0; i < nz_; ++i) {
            double* diag = &R_data[(i * nz_ + i) * K_];
            for (std::size_t k = 0; k < K_; ++k) diag[k] = 1.0;
        }
    }

    [[nodiscard]] double* xptr(std::size_t i) noexcept { return x_data.data() + i * K; }
    [[nodiscard]] const double* xptr(std::size_t i) const noexcept { return x_data.data() + i * K; }
    [[nodiscard]] double* Pptr(std::size_t i, std::size_t j) noexcept { return P_data.data() + (i * nx + j) * K; }
    [[nodiscard]] const double* Pptr(std::size_t i, std::size_t j) const noexcept { return P_data.data() + (i * nx + j) * K; }
    [[nodiscard]] double* Rptr(std::size_t i, std::size_t j) noexcept { return R_data.data() + (i * nz + j) * K; }
    [[nodiscard]] const double* Rptr(std::size_t i, std::size_t j) const noexcept { return R_data.data() + (i * nz + j) * K; }

    void predict() {
        std::vector<double> new_x(nx * K, 0.0);
        for (std::size_t i = 0; i < nx; ++i) {
            double* dst = &new_x[i * K];
            for (std::size_t j = 0; j < nx; ++j) {
                const double fij = F(i, j);
                const double* src = xptr(j);
                for (std::size_t k = 0; k < K; ++k) dst[k] += fij * src[k];
            }
        }
        x_data.swap(new_x);

        std::vector<double> T(nx * nx * K, 0.0);
        for (std::size_t i = 0; i < nx; ++i) {
            for (std::size_t j = 0; j < nx; ++j) {
                double* dst = &T[(i * nx + j) * K];
                for (std::size_t l = 0; l < nx; ++l) {
                    const double fil = F(i, l);
                    const double* plj = Pptr(l, j);
                    for (std::size_t k = 0; k < K; ++k) dst[k] += fil * plj[k];
                }
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            for (std::size_t j = 0; j < nx; ++j) {
                double* dst = Pptr(i, j);
                const double qij = Q(i, j);
                for (std::size_t k = 0; k < K; ++k) dst[k] = qij;
                for (std::size_t l = 0; l < nx; ++l) {
                    const double fjl = F(j, l);
                    const double* til = &T[(i * nx + l) * K];
                    for (std::size_t k = 0; k < K; ++k) dst[k] += fjl * til[k];
                }
            }
        }
        symmetrize_and_floor();
    }

    // NZ=1 scalar fast path (mirrors bank.hpp). For NZ>1 we fall back to a
    // per-symbol classic Joseph-form update.
    void correct(const double* z, Scalar eps = kDefaultEps) {
        if (nz == 1) {
            correct_scalar(z, eps);
        } else {
            correct_generic(z, eps);
        }
    }

    void correct_scalar(const double* z, Scalar eps) {
        std::vector<double> v(nx * K, 0.0);
        for (std::size_t i = 0; i < nx; ++i) {
            double* vi = &v[i * K];
            for (std::size_t j = 0; j < nx; ++j) {
                const double hj = H(0, j);
                const double* pij = Pptr(i, j);
                for (std::size_t k = 0; k < K; ++k) vi[k] += hj * pij[k];
            }
        }
        std::vector<double> S(K);
        const double* r00 = R_data.data();
        for (std::size_t k = 0; k < K; ++k) S[k] = r00[k];
        for (std::size_t i = 0; i < nx; ++i) {
            const double hi = H(0, i);
            const double* vi = &v[i * K];
            for (std::size_t k = 0; k < K; ++k) S[k] += hi * vi[k];
        }
        std::vector<double> inv_S(K);
        for (std::size_t k = 0; k < K; ++k) inv_S[k] = (std::abs(S[k]) > eps) ? 1.0 / S[k] : 0.0;
        std::vector<double> y(K);
        for (std::size_t k = 0; k < K; ++k) y[k] = z[k];
        for (std::size_t i = 0; i < nx; ++i) {
            const double hi = H(0, i);
            const double* xi = xptr(i);
            for (std::size_t k = 0; k < K; ++k) y[k] -= hi * xi[k];
        }
        for (std::size_t k = 0; k < K; ++k) y[k] *= inv_S[k];
        for (std::size_t i = 0; i < nx; ++i) {
            double* xi = xptr(i);
            const double* vi = &v[i * K];
            for (std::size_t k = 0; k < K; ++k) xi[k] += vi[k] * y[k];
        }
        for (std::size_t i = 0; i < nx; ++i) {
            const double* vi = &v[i * K];
            for (std::size_t j = 0; j < nx; ++j) {
                double* pij = Pptr(i, j);
                const double* vj = &v[j * K];
                for (std::size_t k = 0; k < K; ++k) pij[k] -= vi[k] * inv_S[k] * vj[k];
            }
        }
        symmetrize_and_floor();
    }

    // Per-symbol generic NZ>1 correct. We borrow the runtime DynLinearKF math
    // by materializing each filter's state into a DynMat/DynVec, running the
    // standard linear correct, and scattering the result back.
    void correct_generic(const double* z, Scalar eps) {
        for (std::size_t k = 0; k < K; ++k) {
            DynVec xk(nx);
            DynMat Pk(nx, nx);
            DynMat Rk(nz, nz);
            DynVec zk(nz);
            for (std::size_t i = 0; i < nx; ++i) xk[i] = xptr(i)[k];
            for (std::size_t i = 0; i < nx; ++i)
                for (std::size_t j = 0; j < nx; ++j) Pk(i, j) = Pptr(i, j)[k];
            for (std::size_t i = 0; i < nz; ++i)
                for (std::size_t j = 0; j < nz; ++j) Rk(i, j) = Rptr(i, j)[k];
            for (std::size_t i = 0; i < nz; ++i) zk[i] = z[i * K + k];

            DynVec innovation = zk - H * xk;
            (void) dyn_linear_correct_with_innovation(xk, Pk, innovation, H, Rk, eps);

            for (std::size_t i = 0; i < nx; ++i) xptr(i)[k] = xk[i];
            for (std::size_t i = 0; i < nx; ++i)
                for (std::size_t j = 0; j < nx; ++j) Pptr(i, j)[k] = Pk(i, j);
        }
    }

    void update(const double* z, Scalar eps = kDefaultEps) {
        predict();
        correct(z, eps);
    }

private:
    void symmetrize_and_floor() noexcept {
        for (std::size_t i = 0; i < nx; ++i) {
            for (std::size_t j = i + 1; j < nx; ++j) {
                double* pij = Pptr(i, j);
                double* pji = Pptr(j, i);
                for (std::size_t k = 0; k < K; ++k) {
                    const double v = 0.5 * (pij[k] + pji[k]);
                    pij[k] = v;
                    pji[k] = v;
                }
            }
        }
        for (std::size_t i = 0; i < nx; ++i) {
            double* pii = Pptr(i, i);
            for (std::size_t k = 0; k < K; ++k) {
                pii[k] = (pii[k] >= kDefaultVarianceFloor) ? pii[k] : kDefaultVarianceFloor;
            }
        }
    }
};

// -- Runtime-sized Extended Kalman Filter -------------------------------------
//
// State, P, Q, R are runtime-sized. transition / jacobian / measurement /
// measurement_jacobian are template parameters so the bindings can pass any
// callable (typically a lambda wrapping an nb::callable) without paying for
// std::function indirection.

class DynExtendedKalmanFilter {
public:
    std::size_t nx;
    std::size_t nz;
    DynVec x;
    DynMat P;
    DynMat Q;
    DynMat R;
    DynUpdateStats last;

    DynExtendedKalmanFilter(std::size_t nx_, std::size_t nz_)
        : nx(nx_),
          nz(nz_),
          x(nx_),
          P(DynMat::identity(nx_)),
          Q(nx_, nx_),
          R(DynMat::identity(nz_)) {}

    template <class TransitionFn, class TransitionJacobianFn>
    void predict(TransitionFn&& transition, TransitionJacobianFn&& jacobian) {
        DynVec x0 = x;
        DynMat A = jacobian(x0);
        x = transition(x0);
        const DynMat AP = A * P;
        P = AP * transpose(A) + Q;
        symmetrize(P);
        floor_diagonal(P);
    }

    template <class MeasurementFn, class MeasurementJacobianFn>
    DynUpdateStats correct(const DynVec& z,
                            MeasurementFn&& measurement,
                            MeasurementJacobianFn&& jacobian,
                            Scalar eps = kDefaultEps) {
        const DynVec zhat = measurement(x);
        const DynMat H = jacobian(x);
        const DynVec innovation = z - zhat;
        last = dyn_linear_correct_with_innovation(x, P, innovation, H, R, eps);
        return last;
    }
};

// -- Runtime-sized Iterated Extended Kalman Filter ----------------------------

class DynIteratedExtendedKalmanFilter {
public:
    std::size_t nx;
    std::size_t nz;
    DynVec x;
    DynMat P;
    DynMat Q;
    DynMat R;
    DynUpdateStats last;

    DynIteratedExtendedKalmanFilter(std::size_t nx_, std::size_t nz_)
        : nx(nx_),
          nz(nz_),
          x(nx_),
          P(DynMat::identity(nx_)),
          Q(nx_, nx_),
          R(DynMat::identity(nz_)) {}

    template <class TransitionFn, class TransitionJacobianFn>
    void predict(TransitionFn&& transition, TransitionJacobianFn&& jacobian) {
        DynVec x0 = x;
        DynMat A = jacobian(x0);
        x = transition(x0);
        const DynMat AP = A * P;
        P = AP * transpose(A) + Q;
        symmetrize(P);
        floor_diagonal(P);
    }

    template <class MeasurementFn, class MeasurementJacobianFn>
    DynUpdateStats correct(const DynVec& z,
                            MeasurementFn&& measurement,
                            MeasurementJacobianFn&& jacobian,
                            std::size_t max_iterations = 5,
                            Scalar tolerance = 1.0e-10,
                            Scalar eps = kDefaultEps) {
        const DynVec x_prior = x;
        const DynMat P_prior = P;
        DynVec xi = x_prior;
        DynMat Hlast(nz, nx);
        DynUpdateStats stats;

        for (std::size_t iter = 0; iter < max_iterations; ++iter) {
            const DynVec zhat = measurement(xi);
            const DynMat H = jacobian(xi);
            Hlast = H;

            // Re-linearized innovation.
            DynVec innovation = z - zhat + H * (xi - x_prior);
            const DynMat PHt = P_prior * transpose(H);
            stats.S = H * PHt + R;
            symmetrize(stats.S);

            DynMat Sinv(nz, nz);
            if (!inverse(stats.S, Sinv, eps)) { stats.ok = false; return stats; }
            stats.K = PHt * Sinv;

            const DynVec dx = stats.K * innovation;
            DynVec x_next = x_prior;
            for (std::size_t i = 0; i < nx; ++i) x_next[i] += dx[i];

            Scalar step = 0.0;
            for (std::size_t i = 0; i < nx; ++i) {
                const double d = x_next[i] - xi[i];
                step += d * d;
            }
            step = std::sqrt(step);
            xi = x_next;
            stats.innovation = z - measurement(xi);
            stats.nis = dot(stats.innovation, Sinv * stats.innovation);
            stats.ok = true;
            if (step <= tolerance) break;
        }

        x = xi;
        // Joseph-form covariance using the final Jacobian.
        DynMat KH = stats.K * Hlast;
        DynMat I = DynMat::identity(nx);
        DynMat A = I - KH;
        DynMat AP = A * P_prior;
        DynMat new_P = AP * transpose(A);
        DynMat KR = stats.K * R;
        DynMat KRKt = KR * transpose(stats.K);
        for (std::size_t i = 0; i < nx * nx; ++i) new_P.data()[i] += KRKt.data()[i];
        P = new_P;
        symmetrize(P);
        floor_diagonal(P);
        last = stats;
        return last;
    }
};

// -- Runtime-sized Unscented Kalman Filter ------------------------------------

struct DynUnscentedParameters {
    Scalar alpha = 1.0e-3;
    Scalar beta = 2.0;
    Scalar kappa = 0.0;
};

class DynUnscentedKalmanFilter {
public:
    std::size_t nx;
    std::size_t nz;
    DynVec x;
    DynMat P;
    DynMat Q;
    DynMat R;
    DynUnscentedParameters params;
    DynUpdateStats last;

    DynUnscentedKalmanFilter(std::size_t nx_, std::size_t nz_)
        : nx(nx_),
          nz(nz_),
          x(nx_),
          P(DynMat::identity(nx_)),
          Q(nx_, nx_),
          R(DynMat::identity(nz_)) {}

    [[nodiscard]] Scalar lambda() const noexcept {
        return params.alpha * params.alpha * (static_cast<Scalar>(nx) + params.kappa) - static_cast<Scalar>(nx);
    }
    [[nodiscard]] Scalar scale() const noexcept { return static_cast<Scalar>(nx) + lambda(); }
    [[nodiscard]] Scalar wm(std::size_t i) const noexcept {
        return i == 0 ? lambda() / scale() : 1.0 / (2.0 * scale());
    }
    [[nodiscard]] Scalar wc(std::size_t i) const noexcept {
        return i == 0 ? wm(0) + 1.0 - params.alpha * params.alpha + params.beta : wm(i);
    }

    // Build 2*nx+1 sigma points around x with spread sqrt((nx+lambda) * P).
    // Returns false if P fails to factor even after jitter retry.
    bool sigma_points(std::vector<DynVec>& sigma, Scalar jitter = kDefaultJitter) const {
        const std::size_t M = 2 * nx + 1;
        sigma.assign(M, DynVec(nx));
        const Scalar c = scale();
        if (!(c > 0.0)) return false;
        DynMat L(nx, nx);
        DynMat Pc = P * c;
        if (!cholesky_lower(Pc, L, jitter)) return false;
        sigma[0] = x;
        for (std::size_t col = 0; col < nx; ++col) {
            for (std::size_t row = 0; row < nx; ++row) {
                const double d = L(row, col);
                sigma[1 + col][row] = x[row] + d;
                sigma[1 + nx + col][row] = x[row] - d;
            }
        }
        return true;
    }

    template <class TransitionFn>
    bool predict(TransitionFn&& transition, Scalar jitter = kDefaultJitter) {
        std::vector<DynVec> sigma;
        if (!sigma_points(sigma, jitter)) return false;
        const std::size_t M = sigma.size();

        std::vector<DynVec> propagated(M);
        DynVec mean(nx);
        for (std::size_t i = 0; i < M; ++i) {
            propagated[i] = transition(sigma[i]);
            const double w = wm(i);
            for (std::size_t r = 0; r < nx; ++r) mean[r] += propagated[i][r] * w;
        }

        DynMat cov = Q;
        for (std::size_t i = 0; i < M; ++i) {
            DynVec dx(nx);
            for (std::size_t r = 0; r < nx; ++r) dx[r] = propagated[i][r] - mean[r];
            const double w = wc(i);
            for (std::size_t r = 0; r < nx; ++r)
                for (std::size_t c = 0; c < nx; ++c)
                    cov(r, c) += w * dx[r] * dx[c];
        }
        x = mean;
        P = cov;
        symmetrize(P);
        floor_diagonal(P);
        return true;
    }

    template <class MeasurementFn>
    DynUpdateStats correct(const DynVec& z,
                            MeasurementFn&& measurement,
                            Scalar jitter = kDefaultJitter,
                            Scalar eps = kDefaultEps) {
        DynUpdateStats stats;
        std::vector<DynVec> sigma;
        if (!sigma_points(sigma, jitter)) { stats.ok = false; return stats; }
        const std::size_t M = sigma.size();

        std::vector<DynVec> zsigma(M);
        DynVec zmean(nz);
        for (std::size_t i = 0; i < M; ++i) {
            zsigma[i] = measurement(sigma[i]);
            const double w = wm(i);
            for (std::size_t r = 0; r < nz; ++r) zmean[r] += zsigma[i][r] * w;
        }

        DynMat S = R;
        DynMat Pxz(nx, nz);
        for (std::size_t i = 0; i < M; ++i) {
            DynVec dx(nx), dz(nz);
            for (std::size_t r = 0; r < nx; ++r) dx[r] = sigma[i][r] - x[r];
            for (std::size_t r = 0; r < nz; ++r) dz[r] = zsigma[i][r] - zmean[r];
            const double w = wc(i);
            for (std::size_t r = 0; r < nz; ++r)
                for (std::size_t c = 0; c < nz; ++c)
                    S(r, c) += w * dz[r] * dz[c];
            for (std::size_t r = 0; r < nx; ++r)
                for (std::size_t c = 0; c < nz; ++c)
                    Pxz(r, c) += w * dx[r] * dz[c];
        }
        symmetrize(S);

        DynMat Sinv(nz, nz);
        if (!inverse(S, Sinv, eps)) { stats.ok = false; return stats; }
        stats.K = Pxz * Sinv;
        stats.innovation = z - zmean;
        stats.S = S;
        const DynVec dx = stats.K * stats.innovation;
        for (std::size_t r = 0; r < nx; ++r) x[r] += dx[r];
        // P -= K * S * K^T
        DynMat KS = stats.K * S;
        DynMat KSKt = KS * transpose(stats.K);
        for (std::size_t i = 0; i < nx * nx; ++i) P.data()[i] -= KSKt.data()[i];
        symmetrize(P);
        floor_diagonal(P);
        stats.nis = dot(stats.innovation, Sinv * stats.innovation);
        stats.ok = true;
        last = stats;
        return stats;
    }
};

// -- Runtime-sized Ensemble Kalman Filter (deterministic) ---------------------
//
// Same shape as the templated EnsembleKalmanFilter<NX, NZ, EnsembleSize=8> in
// kalman.hpp: a 8-member ensemble representing the state distribution. Smaller
// ensembles are possible but the Python binding only ever exposed size=8 so we
// match that here.

class DynEnsembleKalmanFilter {
public:
    static constexpr std::size_t EnsembleSize = 8;

    std::size_t nx;
    std::size_t nz;
    std::vector<DynVec> members;
    DynVec x;
    DynMat P;
    DynMat R;
    DynUpdateStats last;

    DynEnsembleKalmanFilter(std::size_t nx_, std::size_t nz_)
        : nx(nx_),
          nz(nz_),
          members(EnsembleSize, DynVec(nx_)),
          x(nx_),
          P(nx_, nx_),
          R(DynMat::identity(nz_)) {}

    void recompute_mean_covariance() {
        for (std::size_t i = 0; i < nx; ++i) x[i] = 0.0;
        const Scalar inv_n = 1.0 / static_cast<Scalar>(EnsembleSize);
        for (const auto& m : members)
            for (std::size_t i = 0; i < nx; ++i) x[i] += m[i] * inv_n;
        for (std::size_t i = 0; i < nx * nx; ++i) P.data()[i] = 0.0;
        const Scalar inv_nm1 = 1.0 / static_cast<Scalar>(EnsembleSize - 1);
        for (const auto& m : members) {
            DynVec dx(nx);
            for (std::size_t i = 0; i < nx; ++i) dx[i] = m[i] - x[i];
            for (std::size_t i = 0; i < nx; ++i)
                for (std::size_t j = 0; j < nx; ++j) P(i, j) += inv_nm1 * dx[i] * dx[j];
        }
        symmetrize(P);
        floor_diagonal(P);
    }

    template <class TransitionFn>
    void predict(TransitionFn&& transition) {
        for (auto& m : members) m = transition(m);
        recompute_mean_covariance();
    }

    template <class MeasurementFn>
    DynUpdateStats correct_deterministic(const DynVec& z,
                                          MeasurementFn&& measurement,
                                          Scalar eps = kDefaultEps) {
        DynUpdateStats stats;
        std::vector<DynVec> y_members(EnsembleSize);
        DynVec y_mean(nz);
        const Scalar inv_n = 1.0 / static_cast<Scalar>(EnsembleSize);
        const Scalar inv_nm1 = 1.0 / static_cast<Scalar>(EnsembleSize - 1);
        for (std::size_t i = 0; i < EnsembleSize; ++i) {
            y_members[i] = measurement(members[i]);
            for (std::size_t r = 0; r < nz; ++r) y_mean[r] += y_members[i][r] * inv_n;
        }

        DynMat Pxy(nx, nz);
        DynMat Pyy = R;
        for (std::size_t i = 0; i < EnsembleSize; ++i) {
            DynVec dx(nx), dy(nz);
            for (std::size_t r = 0; r < nx; ++r) dx[r] = members[i][r] - x[r];
            for (std::size_t r = 0; r < nz; ++r) dy[r] = y_members[i][r] - y_mean[r];
            for (std::size_t r = 0; r < nx; ++r)
                for (std::size_t c = 0; c < nz; ++c) Pxy(r, c) += inv_nm1 * dx[r] * dy[c];
            for (std::size_t r = 0; r < nz; ++r)
                for (std::size_t c = 0; c < nz; ++c) Pyy(r, c) += inv_nm1 * dy[r] * dy[c];
        }
        symmetrize(Pyy);

        DynMat PyyInv(nz, nz);
        if (!inverse(Pyy, PyyInv, eps)) { stats.ok = false; return stats; }
        stats.K = Pxy * PyyInv;
        stats.innovation = z - y_mean;
        stats.S = Pyy;

        // Update each member by its own innovation z - y_member.
        for (std::size_t i = 0; i < EnsembleSize; ++i) {
            DynVec yi(nz);
            for (std::size_t r = 0; r < nz; ++r) yi[r] = z[r] - y_members[i][r];
            DynVec dxi = stats.K * yi;
            for (std::size_t r = 0; r < nx; ++r) members[i][r] += dxi[r];
        }

        recompute_mean_covariance();
        stats.nis = dot(stats.innovation, PyyInv * stats.innovation);
        stats.ok = true;
        last = stats;
        return stats;
    }
};

}  // namespace kalman
