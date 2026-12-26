# TODO

Deferred work captured during recent sessions. Each item has a rough sketch of
what it'd take so future-you (or future-me) can decide quickly whether it's
worth picking up.

## Smoother — feature gaps

### Joint bands across time (cross-time posterior covariance)

`smooth(record_covariances=True)` returns the marginal smoothed covariance
`P_t^s` at each timestep. `smooth_with_bands(...)` consequently produces
*per-timestep* Gaussian bands: each individual point has the stated coverage,
but a single sampled trajectory does *not* stay inside the band with that
coverage (because consecutive smoothed states are correlated).

For applications that need joint distributions over consecutive states — e.g.
finance P&L over a holding window, joint anomaly scoring across a window — the
cross-time covariance is needed:

```
Cov(x_t, x_{t+1} | z_{1:N}) = J_t · P_{t+1}^s
```

where `J_t = P_t^f · F^T · (P_{t+1}^p)^{-1}` is the smoother gain (already
computed internally inside `rts_smooth_step`; just not exported).

**Sketch:**
- Add an opt-in `record_smoother_gains=True` to `LinearKalmanFilter.smooth(...)`.
  Allocate an `(N-1, NX, NX)` output buffer and write `J_t` per backward step.
- Optionally add a `smooth_with_joint_bands(...)` helper that draws posterior
  samples by walking forward with the joint chain
  `x_t | x_{t+1}, z_{1:N} ~ N(x_t^s + J_t (x_{t+1} - x_{t+1}^s), P_t^s - J_t P_{t+1}^s J_t^T)`
  and returns trajectory bands (per-path coverage) rather than per-point bands.
- Memory cost: another `N · NX²` doubles when enabled. Same shape budget as
  smoothed covariances.

**Difficulty:** half a day.

### Heavy-tailed / non-Gaussian band variants

`smooth_with_bands(...)` uses a normal z-score. That's correct under the
filter's stated model (Gaussian innovations) but understates uncertainty when
real residuals are fat-tailed — common in finance.

**Options:**
- A `distribution="t"` / `df=...` argument that uses Student-t quantiles
  (`scipy.stats.t.ppf` or a stdlib equivalent). Inflates the bands but doesn't
  change the underlying Gaussian smoothing.
- An empirical-quantile mode: given a calibration tape, fit the residual
  distribution and use empirical quantiles instead of z-scores.
- A scale-inflation argument: `tail_factor=1.5` simply multiplies stddev
  before banding. Crude but useful as a knob.

None of these change what the smoother computes; they're all band-construction
sugar on top.

**Difficulty:** an hour for the t-distribution variant, more for the empirical
calibrator.

## Smoother — coverage gaps

### EKF / IEKF / UKF smoothers

Only `LinearKalmanFilter.smooth(...)` is implemented. The same RTS structure
extends to EKF/IEKF (use the Jacobian at each step in place of `F`) and to
UKF (the *unscented* RTS smoother uses sigma-point statistics for the
backward pass).

**Sketch (EKF/IEKF):**
- Forward pass needs to store the Jacobian `F_t = transition_jacobian(x_{t-1}^f)`
  at each step in addition to `x^p`, `P^p`, and `P^f` — that's another
  `N · NX²` of storage.
- Backward pass reuses `rts_smooth_step` with `F_t` per step.
- Python binding mirrors the linear `smooth` API but takes the same Python
  callbacks as `ExtendedKalmanFilter.update_many`.

**Sketch (UKF):**
- Different math: the URTS uses sigma-point statistics
  `(x_t^p, P_t^p, P_{t, t+1}^{cross})` to compute the smoother gain.
- Forward pass needs to store the cross-covariance per step.

**Difficulty:** EKF/IEKF: a day. UKF: a day or two (different formulas).

### Documentation surface

- README has no section on `smooth(...)` or `smooth_with_bands(...)`.
- CHANGELOG hasn't been updated for the smoother work; the file currently
  ends at the `update_many` extension.
- No worked example anywhere of using bands for plotting or downstream
  decisions.

**Difficulty:** an hour.

## Other deferred items (from earlier sessions)

### Square-root filter form

Currently a covariance-form implementation. For pathological problems
(very ill-conditioned `P`, near-singular `S`) a square-root form (UDU or
Cholesky factor of `P`) is numerically more stable. Not faster, just safer.
Lower priority unless real workloads hit NIS blowups.

**Difficulty:** non-trivial — meaningful rewrite of the core update path.

### Multi-symbol parallel filter

A `LinearKalmanFilterBank<NX, NZ, K>` that runs `K` independent filters on
`K` tapes in one C++ call (one shared model, different state vectors). The
inner loop over `K` is the natural SIMD axis. Useful if backtesting many
symbols at once is a real workload.

**Difficulty:** a day plus the API design.

### Type stubs (`kalman/__init__.pyi`)

Improves IDE/mypy ergonomics. Hand-written stub covering the factories,
filter classes, smoother, bands helper, and tuners.

**Difficulty:** an hour or two.
