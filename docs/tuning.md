# Tuning filter parameters from data

`kalman.LinearKalmanTuner` and friends are thin Python wrappers over a C++
heuristic that fits `Q`, `R`, and the initial covariance from a sample trace.

```python
import kalman

data = np.asarray(price_ticks, dtype=float)
params = kalman.LinearKalmanTuner(nx=2, nz=1).update(data)
# params is a NamedTuple-shaped object; splat it into the factory
kf = kalman.LinearKalmanFilter(*params)
```

The returned struct is a `NamedTuple` with the fields the factory accepts in
positional order, so `LinearKalmanFilter(*params)` always works.

## Tuner classes

| Tuner | For filter | Returns |
| --- | --- | --- |
| `LinearKalmanTuner(nx, nz, model="auto")` | `LinearKalmanFilter` | `(nx, nz, x, P, F, Q, H, R)` |
| `ExtendedKalmanTuner(nx, nz)` | `ExtendedKalmanFilter` | `(nx, nz, x, P, Q, R)` |
| `IteratedExtendedKalmanTuner(nx, nz)` | `IteratedExtendedKalmanFilter` | same as EKF |
| `UnscentedKalmanTuner(nx, nz)` | `UnscentedKalmanFilter` | `(nx, nz, x, P, Q, R, alpha, beta, kappa)` |
| `EnsembleKalmanTuner(nx, nz, ensemble_size=8)` | `EnsembleKalmanFilter` | `(nx, nz, ensemble_size, members, R)` |
| `RangeBearingEKF2DTuner(...)` | `RangeBearingEKF2D` | parameters for the factory |

Each has a matching `…Tuning` NamedTuple that you can access directly if you
don't want to splat:

```python
tuning = kalman.LinearKalmanTuner(2, 1).update(data)
tuning.Q
# (Q matrix as flat list)
```

## What the tuner does

The C++ helper `linear_recommendation()` estimates:

1. **`R`**: empirical measurement-noise variance from the high-frequency
   residuals of a smoothed reference signal.
2. **`Q`**: process noise that explains the residual energy after removing the
   measurement noise contribution.
3. **`x`, `P`**: initialize at the first sample's value with a covariance
   inflated from the measured variance.
4. **`F`, `H`**: chosen by the requested `model` (random walk, constant
   velocity, constant acceleration, or auto-detect).

It's a heuristic — fine for a first cut, expect to tune by hand for
production. The `minimum_variance` floor keeps `R` and `Q` from collapsing
when the trace is short or pathological.

## Per-tick `delta_t` for tuning

For unevenly-sampled traces:

```python
tuning = kalman.LinearKalmanTuner(2, 1).update(data, delta_t=dts)
```

The tuner advances its internal reference with the same per-tick `delta_t`
the filter will see at runtime — useful for kinematic shapes.

## Nonlinear tuners

`ExtendedKalmanTuner`, `IteratedExtendedKalmanTuner`,
`UnscentedKalmanTuner`, `EnsembleKalmanTuner` fit `Q` and `R` against a
**linearized** model of the trace. You still need to supply transition /
measurement callbacks at runtime — the tuner doesn't try to learn the model
structure, only the noise covariances.

For UKF, the returned tuning also includes `alpha`, `beta`, `kappa` set to
the standard Gaussian-state defaults; override them post-fit if you have a
reason.

For EnKF, the tuning includes initial `members` sampled from `N(x0, P0)`.
Each ensemble member is a perturbation around the data's first sample.
