#pragma once

// bank.hpp
// Bank of K independent linear Kalman filters sharing F, Q, H, but with per-symbol
// state (x), covariance (P), and measurement noise (R).
//
// Storage is SoA with K as the inner stride so per-symbol operations vectorize across
// K naturally. Reusable workspaces avoid per-call heap allocations.
//
// Layout:
//   x_data[i * K + k]              = filter k's state component i
//   P_data[(i * NX + j) * K + k]   = filter k's P(i, j)
//   R_data[(i * NZ + j) * K + k]   = filter k's R(i, j)
//
// The class is templated on NX and NZ (compile-time); K is a runtime constructor arg
// so we don't pay template-instantiation cost for every bank size.

#include <kalman/kalman.hpp>

#include <cmath>
#include <cstddef>
#include <vector>

namespace kalman {

template <std::size_t NX, std::size_t NZ>
class LinearKalmanFilterBank {
    // K_ is declared first so the initializer list runs in declaration order
    // (the public x_data/P_data/R_data members declared below depend on it).
    std::size_t K_;
public:
    explicit LinearKalmanFilterBank(std::size_t K)
        : K_(K),
          x_data(NX * K, 0.0),
          P_data(NX * NX * K, 0.0),
          R_data(NZ * NZ * K, 0.0) {
        // Initialize per-filter to P = I, R = I.
        for (std::size_t i = 0; i < NX; ++i) {
            Scalar* diag = &P_data[(i * NX + i) * K_];
            for (std::size_t k = 0; k < K_; ++k) diag[k] = 1.0;
        }
        for (std::size_t i = 0; i < NZ; ++i) {
            Scalar* diag = &R_data[(i * NZ + i) * K_];
            for (std::size_t k = 0; k < K_; ++k) diag[k] = 1.0;
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return K_; }

    // Shared model
    Mat<NX, NX> F = Mat<NX, NX>::identity();
    Mat<NX, NX> Q{};
    Mat<NZ, NX> H{};

    // Per-symbol state (SoA, K-inner). Public so bindings can memcpy in/out.
    std::vector<Scalar> x_data;
    std::vector<Scalar> P_data;
    std::vector<Scalar> R_data;

    // SoA accessors
    [[nodiscard]] Scalar* x(std::size_t i) noexcept { return x_data.data() + i * K_; }
    [[nodiscard]] const Scalar* x(std::size_t i) const noexcept { return x_data.data() + i * K_; }
    [[nodiscard]] Scalar* P(std::size_t i, std::size_t j) noexcept { return P_data.data() + (i * NX + j) * K_; }
    [[nodiscard]] const Scalar* P(std::size_t i, std::size_t j) const noexcept { return P_data.data() + (i * NX + j) * K_; }
    [[nodiscard]] Scalar* R(std::size_t i, std::size_t j) noexcept { return R_data.data() + (i * NZ + j) * K_; }
    [[nodiscard]] const Scalar* R(std::size_t i, std::size_t j) const noexcept { return R_data.data() + (i * NZ + j) * K_; }

    // ---- Predict ----
    void predict() noexcept {
        ws_x.assign(NX * K_, 0.0);
        ws_T.assign(NX * NX * K_, 0.0);

        // new_x[i, k] = sum_j F(i, j) * x[j, k]
        for (std::size_t i = 0; i < NX; ++i) {
            Scalar* dst = &ws_x[i * K_];
            const Scalar fi0 = F(i, 0);
            const Scalar* x0 = x(0);
            for (std::size_t k = 0; k < K_; ++k) dst[k] = fi0 * x0[k];
            for (std::size_t j = 1; j < NX; ++j) {
                const Scalar fij = F(i, j);
                const Scalar* xj = x(j);
                for (std::size_t k = 0; k < K_; ++k) dst[k] += fij * xj[k];
            }
        }
        x_data.swap(ws_x);

        // T = F · P, then P = T · F^T + Q
        for (std::size_t i = 0; i < NX; ++i) {
            for (std::size_t j = 0; j < NX; ++j) {
                Scalar* dst = &ws_T[(i * NX + j) * K_];
                const Scalar fi0 = F(i, 0);
                const Scalar* p0j = P(0, j);
                for (std::size_t k = 0; k < K_; ++k) dst[k] = fi0 * p0j[k];
                for (std::size_t l = 1; l < NX; ++l) {
                    const Scalar fil = F(i, l);
                    const Scalar* plj = P(l, j);
                    for (std::size_t k = 0; k < K_; ++k) dst[k] += fil * plj[k];
                }
            }
        }
        for (std::size_t i = 0; i < NX; ++i) {
            for (std::size_t j = 0; j < NX; ++j) {
                Scalar* dst = P(i, j);
                const Scalar qij = Q(i, j);
                const Scalar fj0 = F(j, 0);
                const Scalar* ti0 = &ws_T[(i * NX + 0) * K_];
                for (std::size_t k = 0; k < K_; ++k) dst[k] = qij + fj0 * ti0[k];
                for (std::size_t l = 1; l < NX; ++l) {
                    const Scalar fjl = F(j, l);
                    const Scalar* til = &ws_T[(i * NX + l) * K_];
                    for (std::size_t k = 0; k < K_; ++k) dst[k] += fjl * til[k];
                }
            }
        }
        symmetrize_and_floor_P();
    }

    void set_delta_t(Scalar dt) noexcept requires (NX == 2 * NZ || NX == 3 * NZ) {
        if constexpr (NX == 2 * NZ) {
            for (std::size_t i = 0; i < NZ; ++i) F(i, NZ + i) = dt;
        } else {
            for (std::size_t i = 0; i < NZ; ++i) {
                F(i, NZ + i) = dt;
                F(i, 2 * NZ + i) = 0.5 * dt * dt;
                F(NZ + i, 2 * NZ + i) = dt;
            }
        }
    }

    void predict_kinematic(Scalar dt) noexcept requires (NX == 2 * NZ || NX == 3 * NZ) {
        set_delta_t(dt);

        if constexpr (NX == 2 * NZ) {
            // State: x[i] += dt * x[NZ+i]
            for (std::size_t i = 0; i < NZ; ++i) {
                Scalar* xi = x(i);
                const Scalar* xnzi = x(NZ + i);
                for (std::size_t k = 0; k < K_; ++k) xi[k] += dt * xnzi[k];
            }
            // P: row pass then column pass
            for (std::size_t i = 0; i < NZ; ++i) {
                for (std::size_t j = 0; j < NX; ++j) {
                    Scalar* pij = P(i, j);
                    const Scalar* pnzij = P(NZ + i, j);
                    for (std::size_t k = 0; k < K_; ++k) pij[k] += dt * pnzij[k];
                }
            }
            for (std::size_t i = 0; i < NX; ++i) {
                for (std::size_t j = 0; j < NZ; ++j) {
                    Scalar* pij = P(i, j);
                    const Scalar* pinzj = P(i, NZ + j);
                    for (std::size_t k = 0; k < K_; ++k) pij[k] += dt * pinzj[k];
                }
            }
        } else {
            const Scalar dt2_half = 0.5 * dt * dt;
            // State
            for (std::size_t i = 0; i < NZ; ++i) {
                Scalar* xi = x(i);
                const Scalar* xnzi = x(NZ + i);
                const Scalar* x2nzi = x(2 * NZ + i);
                for (std::size_t k = 0; k < K_; ++k) xi[k] += dt * xnzi[k] + dt2_half * x2nzi[k];
            }
            for (std::size_t i = 0; i < NZ; ++i) {
                Scalar* xnzi = x(NZ + i);
                const Scalar* x2nzi = x(2 * NZ + i);
                for (std::size_t k = 0; k < K_; ++k) xnzi[k] += dt * x2nzi[k];
            }
            // Row pass
            for (std::size_t i = 0; i < NZ; ++i) {
                for (std::size_t j = 0; j < NX; ++j) {
                    Scalar* pij = P(i, j);
                    const Scalar* pnzij = P(NZ + i, j);
                    const Scalar* p2nzij = P(2 * NZ + i, j);
                    for (std::size_t k = 0; k < K_; ++k) pij[k] += dt * pnzij[k] + dt2_half * p2nzij[k];
                }
            }
            for (std::size_t i = 0; i < NZ; ++i) {
                for (std::size_t j = 0; j < NX; ++j) {
                    Scalar* pnzij = P(NZ + i, j);
                    const Scalar* p2nzij = P(2 * NZ + i, j);
                    for (std::size_t k = 0; k < K_; ++k) pnzij[k] += dt * p2nzij[k];
                }
            }
            // Col pass
            for (std::size_t i = 0; i < NX; ++i) {
                for (std::size_t j = 0; j < NZ; ++j) {
                    Scalar* pij = P(i, j);
                    const Scalar* pinzj = P(i, NZ + j);
                    const Scalar* pi2nzj = P(i, 2 * NZ + j);
                    for (std::size_t k = 0; k < K_; ++k) pij[k] += dt * pinzj[k] + dt2_half * pi2nzj[k];
                }
            }
            for (std::size_t i = 0; i < NX; ++i) {
                for (std::size_t j = 0; j < NZ; ++j) {
                    Scalar* pinzj = P(i, NZ + j);
                    const Scalar* pi2nzj = P(i, 2 * NZ + j);
                    for (std::size_t k = 0; k < K_; ++k) pinzj[k] += dt * pi2nzj[k];
                }
            }
        }
        // Add Q
        for (std::size_t i = 0; i < NX; ++i) {
            for (std::size_t j = 0; j < NX; ++j) {
                Scalar* dst = P(i, j);
                const Scalar qij = Q(i, j);
                for (std::size_t k = 0; k < K_; ++k) dst[k] += qij;
            }
        }
        symmetrize_and_floor_P();
    }

    // ---- Correct ----
    //
    // NZ=1 fast path: full SoA SIMD across K. z is a pointer to K measurements.
    void correct_scalar(const Scalar* z, Scalar eps = kDefaultEps) noexcept requires (NZ == 1) {
        ws_v.assign(NX * K_, 0.0);
        ws_K1.assign(K_, 0.0);  // reused for S, y, y_invS
        ws_K2.assign(K_, 0.0);  // reused for inv_S

        // v[i, k] = sum_j P(i, j, k) * H(0, j)
        for (std::size_t i = 0; i < NX; ++i) {
            Scalar* vi = &ws_v[i * K_];
            const Scalar h0 = H(0, 0);
            const Scalar* pi0 = P(i, 0);
            for (std::size_t k = 0; k < K_; ++k) vi[k] = h0 * pi0[k];
            for (std::size_t j = 1; j < NX; ++j) {
                const Scalar hj = H(0, j);
                const Scalar* pij = P(i, j);
                for (std::size_t k = 0; k < K_; ++k) vi[k] += hj * pij[k];
            }
        }

        // S[k] = R(0,0,k) + sum_i H(0, i) * v[i, k]
        Scalar* S = ws_K1.data();
        const Scalar* r00 = R_data.data();
        for (std::size_t k = 0; k < K_; ++k) S[k] = r00[k];
        for (std::size_t i = 0; i < NX; ++i) {
            const Scalar hi = H(0, i);
            const Scalar* vi = &ws_v[i * K_];
            for (std::size_t k = 0; k < K_; ++k) S[k] += hi * vi[k];
        }

        // inv_S guards against tiny S (matches single-filter behavior of not updating
        // when S collapses).
        Scalar* inv_S = ws_K2.data();
        for (std::size_t k = 0; k < K_; ++k) inv_S[k] = (std::abs(S[k]) > eps) ? 1.0 / S[k] : 0.0;

        // y[k] = z[k] - sum_i H(0, i) * x[i, k]
        // Reuse S buffer for y (we're done with S).
        Scalar* y = S;
        for (std::size_t k = 0; k < K_; ++k) y[k] = z[k];
        for (std::size_t i = 0; i < NX; ++i) {
            const Scalar hi = H(0, i);
            const Scalar* xi = x(i);
            for (std::size_t k = 0; k < K_; ++k) y[k] -= hi * xi[k];
        }

        // y_invS[k] = y[k] * inv_S[k]; overwrite y.
        for (std::size_t k = 0; k < K_; ++k) y[k] = y[k] * inv_S[k];

        // x[i, k] += v[i, k] * y_invS[k]
        for (std::size_t i = 0; i < NX; ++i) {
            Scalar* xi = x(i);
            const Scalar* vi = &ws_v[i * K_];
            for (std::size_t k = 0; k < K_; ++k) xi[k] += vi[k] * y[k];
        }

        // P[i, j, k] -= v[i, k] * inv_S[k] * v[j, k]
        for (std::size_t i = 0; i < NX; ++i) {
            const Scalar* vi = &ws_v[i * K_];
            for (std::size_t j = 0; j < NX; ++j) {
                Scalar* pij = P(i, j);
                const Scalar* vj = &ws_v[j * K_];
                for (std::size_t k = 0; k < K_; ++k) pij[k] -= vi[k] * inv_S[k] * vj[k];
            }
        }
        symmetrize_and_floor_P();
    }

    // Generic NZ>1 correct: per-symbol loop using the single-filter algorithm. The
    // per-symbol S inverse can't be cleanly vectorized across K, so this trades the
    // SIMD inner loop for correctness. NZ=1 callers should use correct_scalar.
    void correct(const Scalar* z, Scalar eps = kDefaultEps) noexcept {
        if constexpr (NZ == 1) {
            correct_scalar(z, eps);
            return;
        } else {
            // Build per-symbol Vec/Mat, call linear_correct, write back.
            for (std::size_t k = 0; k < K_; ++k) {
                Vec<NX> xk{};
                Mat<NX, NX> Pk{};
                Mat<NZ, NZ> Rk{};
                Vec<NZ> zk{};
                for (std::size_t i = 0; i < NX; ++i) xk[i] = x_data[i * K_ + k];
                for (std::size_t i = 0; i < NX; ++i)
                    for (std::size_t j = 0; j < NX; ++j)
                        Pk(i, j) = P_data[(i * NX + j) * K_ + k];
                for (std::size_t i = 0; i < NZ; ++i)
                    for (std::size_t j = 0; j < NZ; ++j)
                        Rk(i, j) = R_data[(i * NZ + j) * K_ + k];
                for (std::size_t i = 0; i < NZ; ++i) zk[i] = z[i * K_ + k];

                (void) linear_correct(xk, Pk, zk, H, Rk, eps);

                for (std::size_t i = 0; i < NX; ++i) x_data[i * K_ + k] = xk[i];
                for (std::size_t i = 0; i < NX; ++i)
                    for (std::size_t j = 0; j < NX; ++j)
                        P_data[(i * NX + j) * K_ + k] = Pk(i, j);
            }
        }
    }

    // ---- Convenience ----
    void update(const Scalar* z, Scalar eps = kDefaultEps) noexcept {
        predict();
        if constexpr (NZ == 1) correct_scalar(z, eps);
        else correct(z, eps);
    }

    void update(const Scalar* z, Scalar dt, Scalar eps = kDefaultEps) noexcept
        requires (NX == 2 * NZ || NX == 3 * NZ) {
        predict_kinematic(dt);
        if constexpr (NZ == 1) correct_scalar(z, eps);
        else correct(z, eps);
    }

private:
    void symmetrize_and_floor_P() noexcept {
        for (std::size_t i = 0; i < NX; ++i) {
            for (std::size_t j = i + 1; j < NX; ++j) {
                Scalar* pij = P(i, j);
                Scalar* pji = P(j, i);
                for (std::size_t k = 0; k < K_; ++k) {
                    const Scalar v = 0.5 * (pij[k] + pji[k]);
                    pij[k] = v;
                    pji[k] = v;
                }
            }
        }
        for (std::size_t i = 0; i < NX; ++i) {
            Scalar* pii = P(i, i);
            for (std::size_t k = 0; k < K_; ++k) {
                pii[k] = (pii[k] >= kDefaultVarianceFloor) ? pii[k] : kDefaultVarianceFloor;
            }
        }
    }

    // Reusable workspaces — sized lazily to NX*K, NX*NX*K, etc.
    std::vector<Scalar> ws_x;   // NX * K
    std::vector<Scalar> ws_T;   // NX * NX * K
    std::vector<Scalar> ws_v;   // NX * K
    std::vector<Scalar> ws_K1;  // K
    std::vector<Scalar> ws_K2;  // K
};

}  // namespace kalman
