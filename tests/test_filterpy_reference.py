from __future__ import annotations

import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def filterpy_kalman():
    return pytest.importorskip("filterpy.kalman")


@pytest.fixture(scope="module")
def kalman_module():
    return pytest.importorskip("kalman")


def _make_filterpy(filterpy_kalman, dim_x: int, dim_z: int, x, p, f, q, h, r):
    # np.array (not np.asarray) so we never alias the system-under-test's storage;
    # kf.x and friends now return zero-copy ndarray views into the filter, so an
    # asarray here would have filterpy and fast-kalman silently sharing memory.
    ref = filterpy_kalman.KalmanFilter(dim_x=dim_x, dim_z=dim_z)
    ref.x = np.array(x, dtype=float).reshape(dim_x, 1)
    ref.P = np.array(p, dtype=float).reshape(dim_x, dim_x)
    ref.F = np.array(f, dtype=float).reshape(dim_x, dim_x)
    ref.Q = np.array(q, dtype=float).reshape(dim_x, dim_x)
    ref.H = np.array(h, dtype=float).reshape(dim_z, dim_x)
    ref.R = np.array(r, dtype=float).reshape(dim_z, dim_z)
    return ref


def _assert_filter_matches(kf, ref, *, atol: float = 1.0e-10) -> None:
    np.testing.assert_allclose(np.asarray(kf.x), ref.x.ravel(), rtol=0.0, atol=atol)
    np.testing.assert_allclose(
        np.asarray(kf.P).reshape(ref.P.shape), ref.P, rtol=0.0, atol=atol
    )


def test_scalar_random_walk_matches_filterpy_step_by_step(kalman_module, filterpy_kalman):
    kf = kalman_module.make_scalar_random_walk(
        initial_value=100.0,
        initial_variance=9.0,
        process_variance=0.03,
        measurement_variance=0.25,
    )
    ref = _make_filterpy(
        filterpy_kalman,
        dim_x=1,
        dim_z=1,
        x=[100.0],
        p=[9.0],
        f=[1.0],
        q=[0.03],
        h=[1.0],
        r=[0.25],
    )

    for measurement in [100.4, 100.1, 99.8, 100.8, 101.2, 100.9]:
        ours = kf.update([measurement])
        ref.predict()
        ref.update(np.asarray([[measurement]], dtype=float))

        assert ours["ok"]
        _assert_filter_matches(kf, ref)
        assert math.isfinite(ours["nis"])


def test_constant_velocity_1d_matches_filterpy_step_by_step(kalman_module, filterpy_kalman):
    kf = kalman_module.make_constant_velocity_1d(
        initial_position=10.0,
        initial_velocity=0.5,
        dt=0.25,
        position_variance=4.0,
        velocity_variance=1.5,
        process_position_variance=0.002,
        process_velocity_variance=0.01,
        measurement_variance=0.09,
    )
    ref = _make_filterpy(
        filterpy_kalman,
        dim_x=2,
        dim_z=1,
        x=[10.0, 0.5],
        p=[4.0, 0.0, 0.0, 1.5],
        f=[1.0, 0.25, 0.0, 1.0],
        q=[0.002, 0.0, 0.0, 0.01],
        h=[1.0, 0.0],
        r=[0.09],
    )

    for measurement in [10.1, 10.4, 10.8, 11.0, 11.3, 11.8, 12.0]:
        ours = kf.update([measurement])
        ref.predict()
        ref.update(np.asarray([[measurement]], dtype=float))

        assert ours["ok"]
        _assert_filter_matches(kf, ref)


def test_linear_filter_with_2d_measurement_matches_filterpy(kalman_module, filterpy_kalman):
    kf = kalman_module.LinearKalmanFilter(4, 2)
    kf.x = [100.0, -20.0, 0.4, 0.1]
    kf.P = [
        5.0, 0.1, 0.0, 0.0,
        0.1, 4.0, 0.0, 0.0,
        0.0, 0.0, 0.5, 0.02,
        0.0, 0.0, 0.02, 0.4,
    ]
    kf.F = [
        1.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 1.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
    kf.Q = [
        0.01, 0.0, 0.0, 0.0,
        0.0, 0.02, 0.0, 0.0,
        0.0, 0.0, 0.001, 0.0,
        0.0, 0.0, 0.0, 0.002,
    ]
    kf.H = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    ]
    kf.R = [0.25, 0.03, 0.03, 0.16]

    ref = _make_filterpy(
        filterpy_kalman,
        dim_x=4,
        dim_z=2,
        x=kf.x,
        p=kf.P,
        f=kf.F,
        q=kf.Q,
        h=kf.H,
        r=kf.R,
    )

    measurements = [
        [100.3, -19.8],
        [100.9, -19.7],
        [101.2, -19.5],
        [101.7, -19.4],
        [102.1, -19.0],
    ]

    for measurement in measurements:
        ours = kf.update(measurement)
        ref.predict()
        ref.update(np.asarray(measurement, dtype=float).reshape(2, 1))

        assert ours["ok"]
        _assert_filter_matches(kf, ref)


def test_update_many_matches_filterpy_repeated_updates(kalman_module, filterpy_kalman):
    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.x = [2.0, 0.0]
    kf.P = [2.0, 0.0, 0.0, 1.0]
    kf.F = [1.0, 1.0, 0.0, 1.0]
    kf.Q = [0.01, 0.0, 0.0, 0.02]
    kf.H = [1.0, 0.0]
    kf.R = [0.2]

    ref = _make_filterpy(
        filterpy_kalman,
        dim_x=2,
        dim_z=1,
        x=kf.x,
        p=kf.P,
        f=kf.F,
        q=kf.Q,
        h=kf.H,
        r=kf.R,
    )

    measurements = [2.2, 2.7, 3.0, 3.6, 4.1, 4.8]
    result = kf.update_many(measurements)
    for measurement in measurements:
        ref.predict()
        ref.update(np.asarray([[measurement]], dtype=float))

    assert result["ok"]
    assert result["count"] == len(measurements)
    _assert_filter_matches(kf, ref)
    np.testing.assert_allclose(np.asarray(result["x"]), ref.x.ravel(), rtol=0.0, atol=1.0e-10)


def test_linear_update_accepts_delta_t_without_replacing_f(kalman_module):
    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.F = [1.0, 1.0, 0.0, 1.0]
    kf.H = [1.0, 0.0]
    kf.R = [0.25]

    stats = kf.update([10.0], 2.5)

    assert stats["ok"]
    assert list(kf.F) == pytest.approx([1.0, 2.5, 0.0, 1.0])


def test_linear_update_accepts_explicit_measurement_variance(kalman_module):
    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.H = [1.0, 0.0]

    stats = kf.update([10.0], measurement_variance=0.125)

    assert stats["ok"]
    assert list(kf.R) == pytest.approx([0.125])


def _configure_cv(kalman_module):
    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.x = [10.0, 0.5]
    kf.P = [4.0, 0.0, 0.0, 1.5]
    kf.F = [1.0, 1.0, 0.0, 1.0]
    kf.Q = [0.002, 0.0, 0.0, 0.01]
    kf.H = [1.0, 0.0]
    kf.R = [0.09]
    return kf


def test_update_many_varying_dt_and_mvar_matches_per_call(kalman_module):
    zs = [10.1, 10.4, 10.8, 11.0, 11.3, 11.8, 12.0]
    dts = [0.5, 0.25, 0.5, 1.0, 0.25, 0.5, 0.25]
    mvars = [0.09, 0.08, 0.10, 0.12, 0.07, 0.09, 0.11]

    # Per-tick reference
    ref = _configure_cv(kalman_module)
    for z, dt, mv in zip(zs, dts, mvars):
        ref.update([z], dt, mv)

    # Batched, with state recording
    batch = _configure_cv(kalman_module)
    result = batch.update_many(zs, delta_t=dts, measurement_variance=mvars, record_states=True)

    assert result["ok"]
    assert result["count"] == len(zs)
    assert list(batch.x) == pytest.approx(list(ref.x), rel=0, abs=1e-12)
    assert list(batch.P) == pytest.approx(list(ref.P), rel=0, abs=1e-12)
    assert list(batch.R) == pytest.approx(list(ref.R), rel=0, abs=1e-12)
    assert list(batch.F) == pytest.approx(list(ref.F), rel=0, abs=1e-12)

    states = result["states"]
    assert states.shape == (len(zs), 2)

    # Recompute states via per-tick loop for direct comparison
    rerun = _configure_cv(kalman_module)
    expected_states = []
    for z, dt, mv in zip(zs, dts, mvars):
        rerun.update([z], dt, mv)
        expected_states.append(list(rerun.x))
    import numpy as np
    np.testing.assert_allclose(states, expected_states, rtol=0, atol=1e-12)


def test_update_many_record_states_independent_of_other_options(kalman_module):
    zs = [1.0, 2.0, 3.0]

    kf = kalman_module.LinearKalmanFilter(2, 1)
    kf.F = [1.0, 1.0, 0.0, 1.0]
    kf.H = [1.0, 0.0]
    kf.R = [0.1]

    result = kf.update_many(zs, record_states=True)
    assert result["states"].shape == (3, 2)
    # No record_states -> no "states" key
    result2 = kalman_module.LinearKalmanFilter(2, 1).update_many(zs)
    assert "states" not in result2


def test_update_many_delta_t_rejected_on_non_kinematic(kalman_module):
    import numpy as np
    kf = kalman_module.LinearKalmanFilter(2, 2)  # NX == NZ, not kinematic
    kf.H = [1.0, 0.0, 0.0, 1.0]
    measurements = np.asarray([[1.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        kf.update_many(measurements, delta_t=[1.0])
