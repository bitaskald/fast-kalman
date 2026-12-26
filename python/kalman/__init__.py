# Import-time SIMD dispatch.
#
# The C++ build produces one Python module per ISA backend:
#   kalman._core_generic      — portable baseline, always present
#   kalman._core_x86_avx      — AVX 256-bit FP (Sandy/Ivy Bridge), x86_64 only
#   kalman._core_x86_avx2     — AVX2 + FMA + BMI (Haswell+), x86_64 only
#   kalman._core_x86_avx512   — AVX-512 F/BW/CD/DQ/VL (Skylake-X+), x86_64 only
#
# At import time we ask goblin_cpu_features what the host CPU supports, walk a
# priority list, and pick the first backend whose required features are all
# present AND whose extension module actually shipped in this wheel. We expose
# the result via kalman.backend() for introspection.
#
# Everything below this dispatch block — the factory functions, the tuners,
# smooth_with_bands, etc. — runs against `_core` regardless of which backend
# was chosen, so user code is unaware.

from __future__ import annotations as _annotations

import importlib as _importlib
from functools import lru_cache as _lru_cache

try:
    import goblin_cpu_features as _cpu
except ImportError:  # pragma: no cover - declared as a runtime dep
    _cpu = None


# (backend short name, submodule path, required feature names from goblin_cpu_features).
# Order matters: the first row that the host CPU supports AND whose module is
# actually compiled into this wheel wins. Cross-architecture rows sit next to
# each other safely because only one platform's wheel is ever installed at a time.
_BACKENDS = (
    # x86_64. Names track the ISA flag they were compiled with (no manual
    # SIMD intrinsics in this codebase — the win comes from -march= +
    # gcc 16 autovectorization on the tiny Vec/Mat templates).
    ("avx512",             "kalman._core_x86_avx512",         ("X86_AVX512F",)),
    ("avx2",               "kalman._core_x86_avx2",           ("X86_AVX2", "X86_FMA")),
    ("avx",                "kalman._core_x86_avx",            ("X86_AVX",)),
    # aarch64 Linux (Graviton, Ampere, generic ARM servers)
    ("linux_aarch64_sve",  "kalman._core_linux_aarch64_sve",  ("ARM_SVE",)),
    ("linux_aarch64_asimd", "kalman._core_linux_aarch64_asimd", ("ARM_ASIMD",)),
    # Apple Silicon
    ("macos_arm64_neon",   "kalman._core_macos_arm64_neon",   ("ARM_ASIMD",)),
    # LoongArch64 (Loongson)
    ("loongarch_lasx",     "kalman._core_linux_loongarch64_lasx", ("LA_LASX",)),
    ("loongarch_lsx",      "kalman._core_linux_loongarch64_lsx",  ("LA_LSX",)),
    # PowerPC64 (POWER8+)
    ("powerpc64_vsx",      "kalman._core_linux_powerpc64_vsx",    ("PPC_VSX",)),
    # Portable fallback
    ("generic",            "kalman._core_generic",            ()),
)


@_lru_cache(maxsize=1)
def _detected_features():
    if _cpu is None:
        return frozenset()
    return frozenset(feature.name for feature in _cpu.detect())


def _try_import(module_name):
    """Return (module, error) — module is None if import failed for any reason."""
    try:
        return _importlib.import_module(module_name), None
    except ImportError as exc:
        return None, exc


def _select_backend():
    detected = _detected_features()
    errors = []
    for short, module_name, required in _BACKENDS:
        if required and not set(required).issubset(detected):
            continue
        module, error = _try_import(module_name)
        if module is not None:
            return short, module
        if error is not None:
            errors.append(f"  {module_name}: {error}")
    detail = "\n".join(errors) if errors else "  (no backend modules attempted)"
    raise ImportError(
        "fast-kalman: no usable backend module found. Expected at least "
        "kalman._core_generic to be installed.\nImport attempts:\n" + detail
    )


_BACKEND, _core = _select_backend()


def backend() -> str:
    """Return the short name of the SIMD backend chosen at import time.

    On x86_64: ``"avx512"``, ``"avx2"``, ``"avx"``, or ``"generic"``.
    On aarch64 Linux: ``"linux_aarch64_sve"`` or ``"linux_aarch64_asimd"``.
    On Apple Silicon: ``"macos_arm64_neon"``.
    On LoongArch64: ``"loongarch_lasx"`` or ``"loongarch_lsx"``.
    On ppc64le: ``"powerpc64_vsx"``.
    """
    return _BACKEND


def available_backends() -> list[tuple[str, bool, bool]]:
    """Return ``[(name, compiled, runtime_available), ...]`` for each known backend.

    ``compiled`` reflects whether the wheel ships that module; ``runtime_available``
    reflects whether the host CPU exposes the features it requires.

    Uses importlib.util.find_spec so we don't actually load the candidate modules
    (loading them would re-register nanobind types and trigger noisy warnings).
    """
    from importlib import util as _import_util

    detected = _detected_features()
    out = []
    for short, module_name, required in _BACKENDS:
        try:
            compiled = _import_util.find_spec(module_name) is not None
        except (ImportError, ValueError):
            compiled = False
        runtime_ok = not required or set(required).issubset(detected)
        out.append((short, compiled, runtime_ok))
    return out


# Bind every public symbol from the chosen backend's _core module.
AdaptiveKalmanFilter = _core.AdaptiveKalmanFilter
EnsembleKalmanFilter = _core.EnsembleKalmanFilter
ExtendedKalmanFilter = _core.ExtendedKalmanFilter
IteratedExtendedKalmanFilter = _core.IteratedExtendedKalmanFilter
LinearKalmanFilter = _core.LinearKalmanFilter
LinearKalmanFilterBank = _core.LinearKalmanFilterBank
RangeBearingEKF2D = _core.RangeBearingEKF2D
UnscentedKalmanFilter = _core.UnscentedKalmanFilter
make_constant_acceleration_1d = _core.make_constant_acceleration_1d
make_constant_velocity_1d = _core.make_constant_velocity_1d
make_scalar_random_walk = _core.make_scalar_random_walk
supported_dimensions = _core.supported_dimensions
version = _core.version

_AdaptiveKalmanFilter = AdaptiveKalmanFilter
_EnsembleKalmanFilter = EnsembleKalmanFilter
_ExtendedKalmanFilter = ExtendedKalmanFilter
_IteratedExtendedKalmanFilter = IteratedExtendedKalmanFilter
_LinearKalmanFilter = LinearKalmanFilter
_LinearKalmanFilterBank = LinearKalmanFilterBank
_RangeBearingEKF2D = RangeBearingEKF2D
_UnscentedKalmanFilter = UnscentedKalmanFilter
from .tuning import (
    EnsembleKalmanTuner,
    EnsembleKalmanTuning,
    ExtendedKalmanTuner,
    ExtendedKalmanTuning,
    IteratedExtendedKalmanTuner,
    IteratedExtendedKalmanTuning,
    LinearKalmanTuner,
    LinearKalmanTuning,
    RangeBearingEKF2DTuner,
    RangeBearingEKF2DTuning,
    UnscentedKalmanTuner,
    UnscentedKalmanTuning,
)


def _assign(filter_object, **values):
    for name, value in values.items():
        if value is not None:
            setattr(filter_object, name, value)
    return filter_object


def LinearKalmanFilter(nx, nz, x=None, P=None, F=None, Q=None, H=None, R=None):
    return _assign(_LinearKalmanFilter(nx, nz), x=x, P=P, F=F, Q=Q, H=H, R=R)


def ExtendedKalmanFilter(nx, nz, x=None, P=None, Q=None, R=None):
    return _assign(_ExtendedKalmanFilter(nx, nz), x=x, P=P, Q=Q, R=R)


def IteratedExtendedKalmanFilter(nx, nz, x=None, P=None, Q=None, R=None):
    return _assign(_IteratedExtendedKalmanFilter(nx, nz), x=x, P=P, Q=Q, R=R)


def UnscentedKalmanFilter(
    nx,
    nz,
    x=None,
    P=None,
    Q=None,
    R=None,
    alpha=1.0e-3,
    beta=2.0,
    kappa=0.0,
):
    filter_object = _assign(_UnscentedKalmanFilter(nx, nz), x=x, P=P, Q=Q, R=R)
    filter_object.alpha = alpha
    filter_object.beta = beta
    filter_object.kappa = kappa
    return filter_object


def AdaptiveKalmanFilter(
    nx,
    nz,
    x=None,
    P=None,
    F=None,
    Q=None,
    H=None,
    R=None,
    forgetting=None,
    min_variance=None,
):
    filter_object = _assign(_AdaptiveKalmanFilter(nx, nz), x=x, P=P, F=F, Q=Q, H=H, R=R)
    if forgetting is not None:
        filter_object.forgetting = forgetting
    if min_variance is not None:
        filter_object.min_variance = min_variance
    return filter_object


def EnsembleKalmanFilter(nx, nz, ensemble_size=8, members=None, R=None):
    filter_object = _EnsembleKalmanFilter(nx, nz, ensemble_size)
    if members is not None:
        filter_object.members = members
        filter_object.recompute_mean_covariance()
    if R is not None:
        filter_object.R = R
    return filter_object


def LinearKalmanFilterBank(nx, nz, K, x=None, P=None, F=None, Q=None, H=None, R=None):
    """A bank of K independent linear Kalman filters sharing F, Q, H, with per-symbol x, P, R.

    Returns a templated ``_LinearKalmanFilterBank_NX_NZ`` for the 9 Tier 1 / Tier 2
    (nx, nz) pairs that have a fixed-size specialization compiled in; for every
    other (nx, nz) returns a ``_DynLinearKalmanFilterBank`` whose loops use the
    runtime nx, nz instead of template parameters. Both expose the same flat
    ``(K, NX)`` / ``(K, NX, NX)`` / ``(K, NZ, NZ)`` AoS layouts for x / P / R.
    """
    bank = _LinearKalmanFilterBank(nx, nz, K)
    return _assign(bank, x=x, P=P, F=F, Q=Q, H=H, R=R)


def RangeBearingEKF2D(
    dt=1.0,
    landmark_x=0.0,
    landmark_y=0.0,
    x=None,
    P=None,
    Q=None,
    R=None,
):
    filter_object = _RangeBearingEKF2D()
    filter_object.dt = dt
    filter_object.landmark_x = landmark_x
    filter_object.landmark_y = landmark_y
    return _assign(filter_object, x=x, P=P, Q=Q, R=R)


def _z_scores_for(levels):
    """Return (clamped_levels, z_scores) for two-sided normal coverage at each level.

    Levels must be in (0, 1). They are clamped to [1e-6, 1 - 1e-9] before the z-score
    is computed, so 0.999999 yields a finite z and 0 / 1 are still rejected outright.
    """
    import numpy as _np
    from statistics import NormalDist as _NormalDist

    arr = _np.asarray(levels, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("levels must contain at least one value")
    if not _np.all(_np.isfinite(arr)):
        raise ValueError("levels must be finite")
    if _np.any(arr <= 0.0) or _np.any(arr >= 1.0):
        raise ValueError("each level must be in (0, 1) exclusive")
    clamped = _np.clip(arr, 1.0e-6, 1.0 - 1.0e-9)
    z = _np.array([_NormalDist().inv_cdf(0.5 * (1.0 + lv)) for lv in clamped])
    return clamped, z


def smooth_with_bands(
    kf,
    measurements,
    *,
    levels=(0.95,),
    delta_t=None,
    measurement_variance=None,
    eps=1.0e-15,
):
    """Run ``kf.smooth(...)`` and add per-step Gaussian confidence bands.

    ``levels`` is a sequence of two-sided coverage probabilities in (0, 1), e.g.
    ``[0.75, 0.9, 0.95, 0.99, 0.999]``. For each level the helper computes the
    one-sided z-score ``z`` such that a standard normal falls in ``[-z, +z]``
    with that probability, then per timestep and per state component returns
    ``mean ± z · sqrt(diag(P_smoothed))``.

    Returns the same dict as ``kf.smooth(record_covariances=True)`` plus:

    - ``"levels"``:      ``(L,)`` numpy array of the (clamped) coverage levels
    - ``"z_scores"``:    ``(L,)`` numpy array of the z-scores actually used
    - ``"bands_upper"``: ``(N, NX, L)`` numpy array of upper band values
    - ``"bands_lower"``: ``(N, NX, L)`` numpy array of lower band values

    Index ``bands_upper[:, i, k]`` is the trajectory of the upper band for
    state component ``i`` at level ``levels[k]``.

    Bands assume a Gaussian posterior at each step (the smoother's stated model)
    and are computed from the marginal smoothed variance ``P_smoothed[t, i, i]``.
    Cross-time covariance is not captured; if you need joint bands across time,
    use ``record_covariances=True`` and combine them yourself.
    """
    import numpy as _np

    levels_arr, z_scores = _z_scores_for(levels)

    result = kf.smooth(
        measurements,
        delta_t=delta_t,
        measurement_variance=measurement_variance,
        record_covariances=True,
        eps=eps,
    )

    means = _np.asarray(result["smoothed_states"])          # (N, NX)
    covs = _np.asarray(result["smoothed_covariances"])      # (N, NX, NX)
    variances = _np.diagonal(covs, axis1=1, axis2=2)        # (N, NX)
    # Variance floor in C++ should keep these nonnegative, but clamp defensively
    # so a degenerate zero diagonal never produces a NaN through sqrt.
    stddevs = _np.sqrt(_np.maximum(variances, 0.0))         # (N, NX)
    half_widths = stddevs[..., None] * z_scores             # (N, NX, L)
    means_3d = means[..., None]                              # (N, NX, 1)

    result["levels"] = levels_arr
    result["z_scores"] = z_scores
    result["bands_upper"] = means_3d + half_widths
    result["bands_lower"] = means_3d - half_widths
    return result


def _attach_method(method, classes):
    """Best-effort attach a Python function as a method on each C++-bound class.

    Templated nanobind classes are exposed as ``_LinearKalmanFilter_NX_NZ`` for
    the kept (NX, NZ) pairs; the runtime fallback is ``_DynLinearKalmanFilter``.
    Attaching the method to each lets users write ``kf.smooth_with_bands(...)``
    in addition to the free-function form ``kalman.smooth_with_bands(kf, ...)``.
    Silently skips classes that reject attribute assignment.
    """
    for cls in classes:
        if cls is None:
            continue
        try:
            setattr(cls, method.__name__, method)
        except (TypeError, AttributeError):
            pass


def _smooth_with_bands_method(self, measurements, *, levels=(0.95,),
                               delta_t=None, measurement_variance=None,
                               eps=1.0e-15):
    return smooth_with_bands(
        self,
        measurements,
        levels=levels,
        delta_t=delta_t,
        measurement_variance=measurement_variance,
        eps=eps,
    )


_smooth_with_bands_method.__name__ = "smooth_with_bands"
# Templated _LinearKalmanFilter_NX_NZ for the 9 kept (NX, NZ) pairs plus the
# runtime fallback _DynLinearKalmanFilter. Iterating range(1, 9) × range(1, 9)
# misses on most cells (only 9 templated classes exist after the v0.3.0 trim);
# getattr skips the rest silently.
_attach_method(
    _smooth_with_bands_method,
    [getattr(_core, f"_LinearKalmanFilter_{nx}_{nz}", None)
     for nx in range(1, 9) for nz in range(1, 9)]
    + [getattr(_core, "_DynLinearKalmanFilter", None)],
)


__all__ = [
    "available_backends",
    "backend",
    "AdaptiveKalmanFilter",
    "EnsembleKalmanTuner",
    "EnsembleKalmanTuning",
    "EnsembleKalmanFilter",
    "ExtendedKalmanTuner",
    "ExtendedKalmanTuning",
    "ExtendedKalmanFilter",
    "IteratedExtendedKalmanTuner",
    "IteratedExtendedKalmanTuning",
    "IteratedExtendedKalmanFilter",
    "LinearKalmanTuner",
    "LinearKalmanTuning",
    "LinearKalmanFilter",
    "LinearKalmanFilterBank",
    "RangeBearingEKF2DTuner",
    "RangeBearingEKF2DTuning",
    "RangeBearingEKF2D",
    "UnscentedKalmanTuner",
    "UnscentedKalmanTuning",
    "UnscentedKalmanFilter",
    "make_constant_acceleration_1d",
    "make_constant_velocity_1d",
    "make_scalar_random_walk",
    "smooth_with_bands",
    "supported_dimensions",
    "version",
]
