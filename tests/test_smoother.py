"""Tests for LinearKalmanFilter.smooth (RTS smoother)."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture(scope="module")
def filterpy_kalman():
    return pytest.importorskip("filterpy.kalman")


@pytest.fixture(scope="module")
def kalman_module():
    return pytest.importorskip("kalman")


def _configure_cv(kf, *, x0=(10.0, 0.5), P0=(4.0, 1.5), F=(1.0, 1.0, 0.0, 1.0),
                  Q=(0.002, 0.0, 0.0, 0.01), H=(1.0, 0.0), R=(0.09,)):
    kf.x = list(x0)
    kf.P = [P0[0], 0.0, 0.0, P0[1]]
    kf.F = list(F)
    kf.Q = list(Q)
    kf.H = list(H)
    kf.R = list(R)
    return kf


def _configure_cv_filterpy(filterpy_kalman, *, x0=(10.0, 0.5), P0=(4.0, 1.5),
                            F=(1.0, 1.0, 0.0, 1.0), Q=(0.002, 0.0, 0.0, 0.01),
                            H=(1.0, 0.0), R=(0.09,)):
    ref = filterpy_kalman.KalmanFilter(dim_x=2, dim_z=1)
    ref.x = np.array(x0, dtype=float).reshape(2, 1)
    ref.P = np.array([[P0[0], 0.0], [0.0, P0[1]]], dtype=float)
    ref.F = np.array(F, dtype=float).reshape(2, 2)
    ref.Q = np.array(Q, dtype=float).reshape(2, 2)
    ref.H = np.array(H, dtype=float).reshape(1, 2)
    ref.R = np.array(R, dtype=float).reshape(1, 1)
    return ref


def test_smooth_matches_filterpy_rts(kalman_module, filterpy_kalman):
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3, 11.8, 12.0, 12.2, 12.7, 13.1]

    # Our smoother
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    result = kf.smooth(measurements, record_covariances=True)

    # filterpy reference: run the filter forward, then RTS-smooth the trajectory
    ref = _configure_cv_filterpy(filterpy_kalman)
    filt_xs, filt_Ps = [], []
    for z in measurements:
        ref.predict()
        ref.update(np.asarray([[z]], dtype=float))
        filt_xs.append(ref.x.copy().reshape(-1))
        filt_Ps.append(ref.P.copy())
    filt_xs_arr = np.asarray(filt_xs)
    filt_Ps_arr = np.asarray(filt_Ps)
    smoothed_xs, smoothed_Ps, _, _ = ref.rts_smoother(
        np.asarray([x.reshape(2, 1) for x in filt_xs]),
        filt_Ps_arr,
    )
    smoothed_xs = np.asarray(smoothed_xs).reshape(len(measurements), 2)

    assert result["ok"]
    assert result["count"] == len(measurements)
    np.testing.assert_allclose(result["filtered_states"], filt_xs_arr, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result["filtered_covariances"], filt_Ps_arr, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result["smoothed_states"], smoothed_xs, rtol=0, atol=1e-10)
    np.testing.assert_allclose(result["smoothed_covariances"], np.asarray(smoothed_Ps),
                                rtol=0, atol=1e-10)


def test_smooth_last_step_equals_filter(kalman_module):
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3]
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    result = kf.smooth(measurements, record_covariances=True)

    # The smoother seeds with x_N^s = x_N^f, P_N^s = P_N^f, so the last entries are equal.
    np.testing.assert_allclose(result["smoothed_states"][-1], result["filtered_states"][-1],
                                rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["smoothed_covariances"][-1],
                                result["filtered_covariances"][-1], rtol=0, atol=1e-12)


def test_smooth_reduces_mse_on_synthetic_truth(kalman_module):
    """With known truth, smoothed estimates should have <= MSE than filtered (except at t=N)."""
    rng = np.random.default_rng(7)
    N = 500
    dt = 1.0
    # Ground truth: random-walk velocity, integrated position
    true_v = np.cumsum(rng.normal(0, 0.01, N))
    true_x = np.cumsum(true_v) * dt
    # Noisy measurement of position only
    R = 0.5
    measurements = (true_x + rng.normal(0, np.sqrt(R), N)).tolist()

    kf = _configure_cv(
        kalman_module.LinearKalmanFilter(2, 1),
        x0=(0.0, 0.0), P0=(1.0, 0.1),
        Q=(1e-6, 0.0, 0.0, 1e-4), R=(R,),
    )
    result = kf.smooth(measurements, record_covariances=False)

    filt_pos = np.asarray(result["filtered_states"])[:, 0]
    smooth_pos = np.asarray(result["smoothed_states"])[:, 0]

    filt_mse = float(np.mean((filt_pos - true_x) ** 2))
    smooth_mse = float(np.mean((smooth_pos - true_x) ** 2))

    # Smoother uses future information, so it should be at least as accurate overall.
    # In practice it's noticeably better; check both the weak and a sensible strong bound.
    assert smooth_mse <= filt_mse, f"smoother MSE {smooth_mse} > filter MSE {filt_mse}"
    assert smooth_mse < 0.9 * filt_mse, (
        f"expected smoother to improve MSE by >10%, got filter={filt_mse:.6f}, "
        f"smoother={smooth_mse:.6f}"
    )


def test_smooth_with_varying_dt_matches_per_tick(kalman_module):
    """smooth(..., delta_t=[...]) should produce the same filtered trajectory as a per-tick
    loop with the same delta_t per tick."""
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3, 11.8, 12.0]
    dts = [0.5, 0.25, 0.5, 1.0, 0.25, 0.5, 0.25]

    # Per-tick reference using kf.update(z, dt)
    ref = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    ref_filtered = []
    for z, dt in zip(measurements, dts):
        ref.update([z], dt)
        ref_filtered.append(list(ref.x))

    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    result = kf.smooth(measurements, delta_t=dts)

    assert result["ok"]
    np.testing.assert_allclose(
        np.asarray(result["filtered_states"]), np.asarray(ref_filtered),
        rtol=0, atol=1e-12,
    )
    # Smoothed last step equals filtered last step.
    np.testing.assert_allclose(
        result["smoothed_states"][-1], result["filtered_states"][-1],
        rtol=0, atol=1e-12,
    )


def test_smooth_record_covariances_optional(kalman_module):
    measurements = [1.0, 2.0, 3.0, 4.0]
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))

    result_no_covs = kf.smooth(measurements)
    assert "filtered_states" in result_no_covs
    assert "smoothed_states" in result_no_covs
    assert "filtered_covariances" not in result_no_covs
    assert "smoothed_covariances" not in result_no_covs

    kf2 = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    result_with_covs = kf2.smooth(measurements, record_covariances=True)
    assert result_with_covs["filtered_covariances"].shape == (4, 2, 2)
    assert result_with_covs["smoothed_covariances"].shape == (4, 2, 2)


def test_smooth_rejects_delta_t_on_non_kinematic(kalman_module):
    kf = kalman_module.LinearKalmanFilter(2, 2)  # NX == NZ, not kinematic
    kf.H = [1.0, 0.0, 0.0, 1.0]
    measurements = np.asarray([[1.0, 2.0], [1.1, 2.1]], dtype=np.float64)
    with pytest.raises(ValueError):
        kf.smooth(measurements, delta_t=[1.0, 1.0])


def test_smooth_preserves_F_after_varying_dt(kalman_module):
    """smooth() should restore kf.F to its pre-call value after using set_delta_t internally."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    initial_F = list(kf.F)
    _ = kf.smooth([1.0, 2.0, 3.0], delta_t=[0.25, 0.5, 0.75])
    assert list(kf.F) == pytest.approx(initial_F)


# ---- smooth_with_bands ----------------------------------------------------

def test_smooth_with_bands_z_scores_match_known_values(kalman_module):
    """Z-scores for canonical confidence levels should match published values."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3]
    result = kalman_module.smooth_with_bands(
        kf, measurements, levels=[0.75, 0.9, 0.95, 0.99, 0.999]
    )
    z = result["z_scores"]
    # Reference values from standard normal tables
    expected = [1.15035, 1.64485, 1.95996, 2.57583, 3.29053]
    np.testing.assert_allclose(z, expected, rtol=0, atol=1e-4)


def test_smooth_with_bands_method_equivalent_to_function(kalman_module):
    """The monkey-patched method should produce identical results to the free function."""
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3]
    kf1 = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    kf2 = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))

    fn_result = kalman_module.smooth_with_bands(kf1, measurements, levels=[0.95])
    method_result = kf2.smooth_with_bands(measurements, levels=[0.95])

    np.testing.assert_array_equal(fn_result["bands_upper"], method_result["bands_upper"])
    np.testing.assert_array_equal(fn_result["bands_lower"], method_result["bands_lower"])
    np.testing.assert_array_equal(fn_result["smoothed_states"], method_result["smoothed_states"])


def test_smooth_with_bands_shapes_and_symmetry(kalman_module):
    """Output shapes and band symmetry (lower + upper = 2 * mean)."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = list(np.linspace(1.0, 5.0, 30))
    levels = [0.75, 0.9, 0.95, 0.99, 0.999]

    result = kf.smooth_with_bands(measurements, levels=levels)

    N, NX, L = 30, 2, len(levels)
    assert result["levels"].shape == (L,)
    assert result["z_scores"].shape == (L,)
    assert result["bands_upper"].shape == (N, NX, L)
    assert result["bands_lower"].shape == (N, NX, L)
    assert result["smoothed_states"].shape == (N, NX)
    assert result["smoothed_covariances"].shape == (N, NX, NX)

    # Bands symmetric about the smoothed mean.
    means_3d = result["smoothed_states"][..., None]
    midpoints = 0.5 * (result["bands_upper"] + result["bands_lower"])
    np.testing.assert_allclose(midpoints, np.broadcast_to(means_3d, (N, NX, L)),
                                rtol=0, atol=1e-12)

    # Half-widths grow monotonically with confidence level.
    half_widths = result["bands_upper"] - result["bands_lower"]
    for i in range(NX):
        for t in range(N):
            sequence = half_widths[t, i, :]
            assert all(sequence[k] < sequence[k + 1] for k in range(L - 1)), (
                f"half-widths must be strictly increasing in level at t={t}, i={i}: {sequence}"
            )


def test_smooth_with_bands_matches_manual_computation(kalman_module):
    """Bands should equal mean ± z * sqrt(diag(P_smoothed)) computed by hand."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = [10.1, 10.4, 10.8, 11.0, 11.3, 11.8, 12.0]
    result = kf.smooth_with_bands(measurements, levels=[0.95])

    means = np.asarray(result["smoothed_states"])
    covs = np.asarray(result["smoothed_covariances"])
    stddevs = np.sqrt(np.diagonal(covs, axis1=1, axis2=2))
    z = result["z_scores"][0]

    expected_upper = means + z * stddevs
    expected_lower = means - z * stddevs

    np.testing.assert_allclose(result["bands_upper"][:, :, 0], expected_upper,
                                rtol=0, atol=1e-12)
    np.testing.assert_allclose(result["bands_lower"][:, :, 0], expected_lower,
                                rtol=0, atol=1e-12)


def test_smooth_with_bands_rejects_out_of_range(kalman_module):
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = [1.0, 2.0, 3.0]
    for bad in ([], [0.0], [1.0], [-0.1], [1.1], [0.5, 0.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            kf.smooth_with_bands(measurements, levels=bad)


def test_smooth_with_bands_accepts_single_scalar_level(kalman_module):
    """Convenient: passing a single float, not just a sequence."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = [1.0, 2.0, 3.0, 4.0]
    result = kf.smooth_with_bands(measurements, levels=0.95)
    assert result["bands_upper"].shape == (4, 2, 1)


def test_smooth_with_bands_clamps_extreme_levels(kalman_module):
    """Passing 0.9999999999 should be clamped to a finite z-score, not raise or return inf."""
    kf = _configure_cv(kalman_module.LinearKalmanFilter(2, 1))
    measurements = [1.0, 2.0, 3.0]
    result = kf.smooth_with_bands(measurements, levels=[0.9999999999])
    assert np.all(np.isfinite(result["z_scores"]))
    assert np.all(np.isfinite(result["bands_upper"]))
    assert np.all(np.isfinite(result["bands_lower"]))
