"""Tests for LinearKalmanFilterBank: K-symbol parallel linear Kalman filtering."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def kalman_module():
    return pytest.importorskip("kalman")


def _make_bank_2x1(kalman_module, K, x0=None, P0=None, R0=0.25):
    bank = kalman_module.LinearKalmanFilterBank(2, 1, K)
    bank.F = [1.0, 1.0, 0.0, 1.0]
    bank.Q = [1e-4, 0.0, 0.0, 1e-3]
    bank.H = [1.0, 0.0]
    # x: shape (K, 2)
    if x0 is None:
        x0 = np.zeros((K, 2))
    bank.x = np.asarray(x0, dtype=float).reshape(-1)
    # P: shape (K, 2, 2)
    if P0 is None:
        P0 = np.tile(np.eye(2), (K, 1, 1)) * 4.0
    bank.P = np.asarray(P0, dtype=float).reshape(-1)
    # R: shape (K, 1, 1)
    if np.isscalar(R0):
        R = np.full((K, 1, 1), R0, dtype=float)
    else:
        R = np.asarray(R0, dtype=float).reshape(K, 1, 1)
    bank.R = R.reshape(-1)
    return bank


def _make_single_2x1(kalman_module, x0, P0, R0):
    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.x = list(x0)
    kf.P = list(np.asarray(P0).reshape(-1))
    kf.F = [1.0, 1.0, 0.0, 1.0]
    kf.Q = [1e-4, 0.0, 0.0, 1e-3]
    kf.H = [1.0, 0.0]
    kf.R = [float(R0)]
    return kf


def _x_arr(bank):
    return np.asarray(bank.x).reshape(bank.K, bank.nx)


def _P_arr(bank):
    return np.asarray(bank.P).reshape(bank.K, bank.nx, bank.nx)


def _R_arr(bank):
    return np.asarray(bank.R).reshape(bank.K, bank.nz, bank.nz)


def test_bank_constructor_dimensions(kalman_module):
    bank = kalman_module.LinearKalmanFilterBank(2, 1, K=5)
    assert bank.K == 5
    assert bank.nx == 2
    assert bank.nz == 1
    assert _x_arr(bank).shape == (5, 2)
    assert _P_arr(bank).shape == (5, 2, 2)
    assert _R_arr(bank).shape == (5, 1, 1)


def test_bank_x_P_R_roundtrip(kalman_module):
    K = 3
    bank = kalman_module.LinearKalmanFilterBank(2, 1, K=K)
    x_in = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    bank.x = x_in.reshape(-1)
    np.testing.assert_allclose(_x_arr(bank), x_in)

    P_in = np.tile(np.eye(2) * 0.7, (K, 1, 1))
    P_in[0, 0, 1] = 0.1
    P_in[0, 1, 0] = 0.1
    bank.P = P_in.reshape(-1)
    np.testing.assert_allclose(_P_arr(bank), P_in)

    R_in = np.array([[[0.1]], [[0.2]], [[0.3]]])
    bank.R = R_in.reshape(-1)
    np.testing.assert_allclose(_R_arr(bank), R_in)


def test_bank_predict_matches_per_filter_loop_NZ1(kalman_module):
    """Bank.predict should produce the same x, P per filter as running K singles."""
    K = 5
    rng = np.random.default_rng(42)
    x0 = rng.normal(0, 1, (K, 2))
    P0 = np.tile(np.eye(2) * 2.0, (K, 1, 1))
    R_per = rng.uniform(0.1, 0.5, K)

    bank = _make_bank_2x1(kalman_module, K, x0=x0, P0=P0, R0=R_per)
    singles = [_make_single_2x1(kalman_module, x0[k], P0[k], R_per[k]) for k in range(K)]

    # Run a few predicts
    for _ in range(3):
        bank.predict()
        for kf in singles:
            kf.predict()

    bank_x = _x_arr(bank)
    bank_P = _P_arr(bank)
    for k in range(K):
        np.testing.assert_allclose(bank_x[k], list(singles[k].x), rtol=0, atol=1e-12)
        np.testing.assert_allclose(bank_P[k].reshape(-1), list(singles[k].P),
                                   rtol=0, atol=1e-12)


def test_bank_update_many_matches_per_filter_loop_NZ1(kalman_module):
    """Full update_many trajectory should match running K singles in parallel."""
    K = 7
    N = 50
    rng = np.random.default_rng(0)
    x0 = rng.normal(0, 1, (K, 2))
    P0 = np.tile(np.eye(2), (K, 1, 1)) * 4.0
    R_per = rng.uniform(0.1, 0.5, K)
    # Each (tick, symbol) gets its own measurement
    zs = rng.normal(0, 1, (N, K)) + np.arange(N).reshape(-1, 1) * 0.1

    bank = _make_bank_2x1(kalman_module, K, x0=x0, P0=P0, R0=R_per)
    result = bank.update_many(zs.reshape(-1), record_states=True)

    assert result["count"] == N
    assert result["K"] == K
    states = np.asarray(result["states"])
    assert states.shape == (N, K, 2)

    # Run K singles and compare
    singles = [_make_single_2x1(kalman_module, x0[k], P0[k], R_per[k]) for k in range(K)]
    expected = np.zeros((N, K, 2))
    for i in range(N):
        for k in range(K):
            singles[k].update([zs[i, k]])
            expected[i, k] = list(singles[k].x)

    np.testing.assert_allclose(states, expected, rtol=0, atol=1e-12)


def test_bank_update_many_with_varying_dt_and_mvar(kalman_module):
    """Per-tick delta_t and per-(tick, symbol) measurement_variance should agree with singles."""
    K = 4
    N = 30
    rng = np.random.default_rng(1)
    x0 = rng.normal(0, 1, (K, 2))
    P0 = np.tile(np.eye(2), (K, 1, 1)) * 2.0
    zs = rng.normal(0, 1, (N, K))
    dts = rng.uniform(0.5, 2.0, N)
    mvars = rng.uniform(0.1, 0.5, (N, K))

    bank = _make_bank_2x1(kalman_module, K, x0=x0, P0=P0, R0=0.25)
    result = bank.update_many(
        zs.reshape(-1),
        delta_t=dts,
        measurement_variance=mvars.reshape(-1),
        record_states=True,
    )
    states = np.asarray(result["states"])

    singles = [_make_single_2x1(kalman_module, x0[k], P0[k], 0.25) for k in range(K)]
    expected = np.zeros((N, K, 2))
    for i in range(N):
        for k in range(K):
            singles[k].update([zs[i, k]], dts[i], mvars[i, k])
            expected[i, k] = list(singles[k].x)

    np.testing.assert_allclose(states, expected, rtol=0, atol=1e-12)


def test_bank_dt_rejected_on_non_kinematic(kalman_module):
    bank = kalman_module.LinearKalmanFilterBank(2, 2, K=3)
    bank.H = list(np.eye(2).reshape(-1))
    zs = np.zeros((1, 3, 2))
    with pytest.raises(ValueError):
        bank.update_many(zs.reshape(-1), delta_t=[1.0])


def test_bank_out_of_range_dims_returns_dyn(kalman_module):
    # Since v0.3.0 the bank dispatches to a runtime-sized fallback for any
    # (nx, nz) outside the 9 kept Tier 1 / Tier 2 pairs, so high-dim banks
    # no longer raise — they return a _DynLinearKalmanFilterBank instead.
    bank = kalman_module.LinearKalmanFilterBank(5, 1, K=3)
    assert bank.nx == 5 and bank.nz == 1 and bank.K == 3
    bank = kalman_module.LinearKalmanFilterBank(2, 5, K=3)
    assert bank.nx == 2 and bank.nz == 5 and bank.K == 3
    with pytest.raises(ValueError):
        kalman_module.LinearKalmanFilterBank(2, 1, K=0)


def test_bank_NZ2_correct_matches_singles(kalman_module):
    """Generic NZ>1 correct path should match per-filter linear_correct."""
    K = 3
    N = 5
    rng = np.random.default_rng(2)

    bank = kalman_module.LinearKalmanFilterBank(2, 2, K=K)
    bank.F = list(np.eye(2).reshape(-1))
    bank.Q = list((np.eye(2) * 1e-3).reshape(-1))
    bank.H = list(np.eye(2).reshape(-1))

    x0 = rng.normal(0, 1, (K, 2))
    bank.x = x0.reshape(-1)
    P0 = np.tile(np.eye(2), (K, 1, 1)) * 2.0
    bank.P = P0.reshape(-1)
    R0 = np.tile(np.eye(2) * 0.3, (K, 1, 1))
    bank.R = R0.reshape(-1)

    zs = rng.normal(0, 1, (N, K, 2))
    result = bank.update_many(zs.reshape(-1), record_states=True)
    states = np.asarray(result["states"])

    # Singles
    singles = []
    for k in range(K):
        kf = kalman_module.LinearKalmanFilter(2, 2)
        kf.x = list(x0[k])
        kf.P = list(P0[k].reshape(-1))
        kf.F = list(np.eye(2).reshape(-1))
        kf.Q = list((np.eye(2) * 1e-3).reshape(-1))
        kf.H = list(np.eye(2).reshape(-1))
        kf.R = list((np.eye(2) * 0.3).reshape(-1))
        singles.append(kf)

    expected = np.zeros((N, K, 2))
    for i in range(N):
        for k in range(K):
            singles[k].update(list(zs[i, k]))
            expected[i, k] = list(singles[k].x)

    np.testing.assert_allclose(states, expected, rtol=0, atol=1e-12)
