# Changelog

## 0.3.0

### Template surface trim + runtime-sized fallback

Pre-0.3.0 the Python extension instantiated every `LinearKalmanFilter<NX, NZ>`,
`AdaptiveKalmanFilter<NX, NZ>`, `ExtendedKalmanFilter<NX, NZ>`,
`IteratedExtendedKalmanFilter<NX, NZ>`, `UnscentedKalmanFilter<NX, NZ>`,
`EnsembleKalmanFilter<NX, NZ, 8>`, and `LinearKalmanFilterBank<NX, NZ>` for
every (NX, NZ) pair in `[1..8] × [1..8]` and emitted a nanobind `nb::class_<>`
plus all of its methods for each. Compiling `bindings.cpp` cost several GB of
memory per backend at `-O3` and OOM-killed the build on smaller machines.

This release replaces the matrix with a two-tier dispatch:

- **9 templated pairs** keep the compiler unroll / autovectorize path:
  `(1,1), (2,1), (3,1), (4,2), (4,4), (6,2), (6,3), (8,4), (8,8)`. These are
  the Tier 1 + Tier 2 shapes the finance benchmark workload hits. Only the
  pure-C++ classes (`LinearKalmanFilter`, `AdaptiveKalmanFilter`,
  `LinearKalmanFilterBank`) get a templated instantiation per pair.
- **Every other (nx, nz)** dispatches to a single runtime-sized class
  (`_DynLinearKalmanFilter`, `_DynAdaptiveKalmanFilter`,
  `_DynLinearKalmanFilterBank`, `_DynExtendedKalmanFilter`,
  `_DynIteratedExtendedKalmanFilter`, `_DynUnscentedKalmanFilter`,
  `_DynEnsembleKalmanFilter`) that uses `std::vector<double>` storage and
  runtime loop bounds. One nb::class_ per filter kind, regardless of dims.
- **EKF / IteratedEKF / UKF / EnKF are always runtime-sized.** Their per-step
  Python callbacks dominate any template-specialization win, so the templated
  variants were pure compile-cost.

User-facing API is unchanged. `kalman.LinearKalmanFilter(nx, nz)` returns a
templated `_LinearKalmanFilter_NX_NZ` for the 9 kept pairs and a
`_DynLinearKalmanFilter` for everything else; same for adaptive and bank. The
Dyn classes implement the same predict / correct / update / update_many /
smooth surface (and update_many_batch for the EnKF), so user code does not
need to know which backing it got.

`LinearKalmanFilterBank` no longer raises `ValueError` for `(nx, nz)` outside
`[1..4]` — high-dim banks now silently return a `_DynLinearKalmanFilterBank`.

#### Build cost impact

`_core_generic` (no `-march`) single-threaded build of `bindings.cpp`:

| | pre-0.3.0 | 0.3.0 |
| --- | ---: | ---: |
| compile time | OOM ≥16 GB | 2:25 / 937 MB peak |

Per-pair templated instantiations went from ~64 down to 9; per-pair callback
instantiations dropped to 0.

### Multi-ISA backend dispatch + abi3 wheels

- One Python module per ISA backend: `_core_generic`, `_core_x86_avx`
  (Sandy/Ivy Bridge), `_core_x86_avx2` (Haswell+), `_core_x86_avx512`
  (Skylake-X+), plus ARM NEON / SVE, LoongArch LSX / LASX, and PowerPC VSX
  variants. **Renamed from `_core_x86_v3` / `_core_x86_v4`** in v0.3.0 — the
  old names tracked the x86-64-vN microarch level (obscure unless you read
  the GCC docs); the new names track the SIMD ISA that the compiler is
  targeting, which is what most people actually care about. Each module is the same
  `bindings.cpp` + `kalman.cpp` translation units compiled with its own
  `-march=` flag, parameterized by the new `KALMAN_MODULE_NAME` macro.
- `python/kalman/__init__.py` picks a backend at import time via
  `goblin_cpu_features.detect()` walking a priority list. Falls back to
  `_core_generic`. Inspectable via `kalman.backend()` and
  `kalman.available_backends()`.
- All backends now build as `Py_LIMITED_API` (nanobind `STABLE_ABI`), so a
  single `cp312-abi3-<plat>` wheel runs on 3.12, 3.13, 3.14, ... The
  per-Python-version wheel matrix (`cp312-cp312`, `cp313-cp313`, ...) is gone.

### Smoother helper

- `kalman.smooth_with_bands(kf, measurements, levels=(0.95,), ...)` runs
  `kf.smooth(...)` and adds per-step Gaussian confidence bands at each
  requested coverage level. Bands assume marginal smoothed variance from
  `P_smoothed[t, i, i]`; cross-time covariance is not captured. Now also
  available as `kf.smooth_with_bands(...)` on templated *and* Dyn linear
  filters.

### RTS smoother on runtime-sized filters

- `_DynLinearKalmanFilter.smooth(measurements, record_covariances=False, eps=1e-15)`
  runs a forward filter pass + backward RTS pass with runtime loop bounds.
  Per-tick `delta_t` / `measurement_variance` are not supported on the runtime
  path and raise `ValueError`, matching the templated bind for non-kinematic
  dims.

## Unreleased

This entry covers a single round of performance and API work on the
`LinearKalmanFilter` hot path and the per-call return type. The library is
backward-compatible; existing user code keeps working.

### Headline benchmark numbers

200,000-tick stock-trades-shaped workload (`NX=2`, `NZ=1`, varying `delta_t` and
`measurement_variance` per tick, including a per-tick `kf.x[1]` velocity read):

| Path | ns/tick | vs. cv2 per-tick |
| --- | ---: | ---: |
| `cv2.KalmanFilter` per tick (mutating `transitionMatrix` and `measurementNoiseCov` each tick) | 3495 | 1.0× (baseline) |
| `kf.update(z, dt, mvar)` + `kf.x[1]` read (per-tick Python loop) | 314 | **11.1×** |
| `kf.update_many(zs, delta_t=..., measurement_variance=...)` (batched) | 26 | **134×** |
| `kf.update_many(..., record_states=True)` (batched + state trajectory) | 31 | **113×** |

Per-call across a finance-shapes sweep (per-Python-call, fixed model):

| shape | fast-kalman | cv2 | speedup |
| --- | ---: | ---: | ---: |
| 1×1 random walk | 394 ns | 3090 ns | 7.8× |
| 2×1 constant velocity | 402 ns | 3073 ns | 7.6× |
| 3×1 constant acceleration | 415 ns | 3115 ns | 7.5× |
| 4×2 pairs CV | 457 ns | 3346 ns | 7.3× |
| 6×3 basket CV | 649 ns | 3624 ns | 5.6× |
| 4×4 factor model | 616 ns | 3457 ns | 5.6× |
| 8×8 factor model | 1747 ns | 4656 ns | 2.7× |

C++-direct (no Python on either side), same shapes:

| shape | fast-kalman | `cv::KalmanFilter` | speedup |
| --- | ---: | ---: | ---: |
| 1×1 | 10 ns | 2459 ns | 235× |
| 2×1 | 20 ns | 2533 ns | 125× |
| 3×1 | 30 ns | 2618 ns | 86× |
| 4×2 | 68 ns | 3071 ns | 45× |
| 6×3 | 226 ns | 3456 ns | 15× |
| 4×4 | 181 ns | 3607 ns | 20× |
| 8×8 | 1143 ns | 8513 ns | 7× |

Run the benchmarks yourself with:

```sh
python benchmarks/benchmark_finance_shapes.py
python benchmarks/benchmark_cpp_core.py --nx=2 --nz=1 --opencv=always
```

### New API

#### `LinearKalmanFilter.update_many` — varying `delta_t`, `measurement_variance`, and state recording

Extended with three new keyword arguments. Old calls still work.

```python
result = kf.update_many(
    measurements,                  # shape (N,) for nz=1, or (N, nz)
    delta_t=None,                  # optional shape (N,); requires nx == 2*nz or nx == 3*nz
    measurement_variance=None,     # optional shape (N,) for nz=1, otherwise (N, nz, nz)
    record_states=False,           # if True, result["states"] is a (N, nx) numpy array
    return_stats=False,            # if True, result["stats"] is a list of per-tick stats handles
    eps=1e-15,
)
```

When `record_states=True`, the entire state trajectory comes back as a single
zero-copy numpy view — letting you replace any per-tick `kf.x[i]` reads in your
Python loop with vectorized numpy reads after the batch returns.

Pattern for replacing a per-tick trading loop:

```python
# Before: per-tick Python loop, reading kf.x[1] each iteration
kf = kalman.make_constant_velocity_1d(...)
velocities = []
for z, dt, mvar in tape:
    kf.update([z], dt, mvar)
    velocities.append(kf.x[1])

# After: one batched call; state trajectory is a numpy view
kf = kalman.make_constant_velocity_1d(...)
result = kf.update_many(
    np.asarray(zs),
    delta_t=np.asarray(dts),
    measurement_variance=np.asarray(mvars),
    record_states=True,
)
velocities = result["states"][:, 1]   # zero-copy
```

For the stock-trades workload that motivated this change, the batched path runs
~10× faster wall-clock than the per-tick loop, and the trading-decision logic
that follows can run as vectorized numpy over `velocities`.

The same per-tick `delta_t`/`measurement_variance` arguments cannot be passed to
`ExtendedKalmanFilter`, `IteratedExtendedKalmanFilter`, `UnscentedKalmanFilter`,
or `EnsembleKalmanFilter`; those filters call back into Python per iteration and
do not benefit from the same batched path.

#### Return type: `update`/`correct`/`predict` now return a lazy stats handle

Per-call methods (`update`, `correct`, `predict`, `correct_scalar`) and the
`kf.last` property now return a lightweight `_UpdateStats_NX_NZ` instance
instead of a fresh `dict`. The object is backward-compatible with code that
reads dict-style:

```python
stats = kf.update(z)
stats.ok                # bool, fast attribute access
stats.nis               # float
stats.innovation        # python list, built only when accessed
stats["ok"]             # also works
"K" in stats            # True
if not kf.update(z):    # __bool__ is the ok flag
    handle_failure()
stats.to_dict()         # if you really want a dict
```

Why: the old dict return allocated a `PyDict` + three `PyList`s + per-element
`PyFloat` boxes on every call, even if the return value was discarded. The
handle defers each list until you ask for it. On the 2×1 hot path this is the
single largest per-call saving in this release (~900 ns/tick → ~50 ns/tick of
return-type overhead).

### C++ core optimizations

These changes are inside `include/kalman/kalman.hpp` and have no API impact;
they make every variant faster.

- **`scalar_correct` rewritten from O(NX⁴) to O(NX²).** For scalar measurements
  the Joseph form `(I − k hᵀ) P (I − h kᵀ) + r k kᵀ` reduces algebraically to
  the rank-1 update `P − k vᵀ` (where `v = P·h`, `k = v/S`), because every
  cross term collapses when `k = v/S`. The new implementation does one rank-1
  sweep instead of the quadruple loop. For `NX=8` this drops the per-update
  covariance work from ~4096 to ~64 multiplications.

- **`linear_correct_with_innovation` dispatches to the scalar path when `NZ==1`.**
  Every `LinearKalmanFilter<NX, 1>::correct` (and `update`) now goes through
  the rank-1 path automatically — including `ExtendedKalmanFilter<NX, 1>` and
  `IteratedExtendedKalmanFilter<NX, 1>`, which delegate to it.

- **Generic correction switched from 4-matmul Joseph form to standard form.**
  The `NZ>1` branch of `linear_correct_with_innovation` now uses
  `P -= K · (H · P)` (one `NX×NZ × NZ×NX` matmul) instead of
  `(I − KH) P (I − KH)ᵀ + K R Kᵀ` (four `N×N` matmuls). The original
  `joseph_covariance` helper is still exported for callers who want it.

- **Kinematic `predict_kinematic(dt)` for constant-velocity and
  constant-acceleration shapes.** When `NX == 2*NZ` or `NX == 3*NZ`,
  `LinearKalmanFilter::update(z, dt, eps)` now bypasses the generic
  `F·P·Fᵀ + Q` matmul chain. The covariance is updated in place via two
  row-shears and two column-shears that exploit the kinematic structure of `F`.
  For `NX=2, NZ=1` this is ~5 multiplies + adds per `P` cell instead of the
  full 8-multiply matmul.

- **`mul_AB_T` and `mul_AT_B` helpers.** Computes `A·Bᵀ` and `Aᵀ·B` directly
  without materializing a transpose temporary. Used in `LinearKalmanFilter::predict`
  (`F·P·Fᵀ` → `mul_AB_T(F·P, F)`), `linear_correct_with_innovation`
  (`P·Hᵀ` → `mul_AB_T(P, H)`, `K·(H·P)` → `mul_AB_T(K, PHt)`), and the EKF,
  IEKF, UKF correct paths.

- **Matmul loop reorder from r-c-k to r-k-c.** The inner loop now reads
  `y(k, c)` with stride 1 instead of stride `C`, which makes
  autovectorization fire reliably at all small sizes.

- **Dropped `alignas(64)` on `Vec` and `Mat`.** Was padding `Vec<1>` from 8
  bytes to 64, `Mat<2,2>` from 32 to 64, etc. — including each element of
  `std::array<Vec<NX>, SigmaCount>` in UKF sigma-point storage. Natural
  alignment is the right call at these sizes; vectorized loads on modern x86
  don't require it.

### Build

- **`CMakeLists.txt` defaults to `Release` when no `CMAKE_BUILD_TYPE` is set**
  and force-passes `-O3` in Release on GCC/Clang. Distro-patched toolchains
  sometimes downgrade Release to `-O2`; this makes optimization predictable.
- New cmake option `KALMAN_TARGET_ARCH` (empty by default) that adds
  `-march=<value>` to the Release flags for both the C++ library and the
  Python extension. Intended for shipping ISA-targeted builds — e.g.
  `cmake -DKALMAN_TARGET_ARCH=x86-64-v3 …` for an AVX2 build, or
  `x86-64-v4` for AVX-512. Do not use `native` if you intend to distribute
  the binary; it bakes in the build host's ISA. (Previously this was a
  boolean `KALMAN_NATIVE_ARCH` that only set `-march=native`.)

### Bindings

- **GIL release on pure-C++ batched paths** (`LinearKalmanFilter.update_many`,
  `LinearKalmanFilter.correct_many`, `AdaptiveKalmanFilter.update_many`,
  `AdaptiveKalmanFilter.correct_many`, `RangeBearingEKF2D.update_many`). Only
  meaningful for multi-threaded callers (a single-threaded loop has no
  contention), and only when `return_stats=False` (per-step stats append needs
  the GIL). Filter variants that call back into Python per iteration —
  `ExtendedKalmanFilter`, `IteratedExtendedKalmanFilter`,
  `UnscentedKalmanFilter`, `EnsembleKalmanFilter` — keep the GIL because their
  callbacks need it.

### Tests

- All existing tests pass unchanged (22 total).
- New tests in `tests/test_filterpy_reference.py` cover the varying-dt /
  varying-mvar / `record_states` paths and verify bit-exact agreement with
  the per-tick reference (0.00e+00 max-abs difference over 1000 ticks).

### New benchmark file

- `benchmarks/benchmark_finance_shapes.py` — sweeps finance-typical shapes
  (1×1, 2×1, 3×1, 4×2, 6×3, 4×4, 8×8) and reports per-call + batched timings
  against `cv2.KalmanFilter`.
