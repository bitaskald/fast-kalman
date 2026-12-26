#!/usr/bin/env python3
"""Benchmark fast-kalman against OpenCV's cv2.KalmanFilter on shapes typical
in quantitative finance.

Shapes covered:
    1x1   scalar level / random walk           (latent vol, dividend yield)
    2x1   local linear trend / const-velocity  (price + drift; the stock-trades hot path)
    3x1   constant-acceleration                (price + velocity + curvature)
    4x2   two correlated assets, each CV       (pair tracking)
    6x3   three correlated assets, each CV     (small basket)
    4x4   4 latent factors, fully observed     (factor model)
    8x8   8 latent factors, fully observed     (larger factor model)

For each shape we report nanoseconds per logical update for:
    * fast-kalman per-call Python loop       kf.update(z)
    * fast-kalman batched C++ loop           kf.update_many(zs)
    * OpenCV per-call Python loop            cv_kf.predict(); cv_kf.correct(z)

For the CV/CA shapes we also report fast-kalman's per-call with a varying
delta_t (kf.update(z, dt, mvar)) since that exercises the kinematic predict
fast path, which is what the README/example uses.

OpenCV does not provide a comparable batch entry point or a varying-dt
shortcut, so those rows show only fast-kalman timings.

Usage:
    python benchmarks/benchmark_finance_shapes.py
    python benchmarks/benchmark_finance_shapes.py --format=json --iters=500000
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import asdict, dataclass

import numpy as np

try:
    import cv2
    HAVE_CV2 = True
except ImportError:
    HAVE_CV2 = False

import kalman


SHAPES = [
    # (nx, nz, kind, label)
    (1, 1, "random-walk",          "1x1  scalar random walk"),
    (2, 1, "constant-velocity",    "2x1  constant-velocity (local linear trend)"),
    (3, 1, "constant-acceleration","3x1  constant-acceleration"),
    (4, 2, "constant-velocity",    "4x2  pairs CV (2 assets, each with velocity)"),
    (6, 3, "constant-velocity",    "6x3  basket CV (3 assets, each with velocity)"),
    (4, 4, "factor",               "4x4  4 factors, fully observed"),
    (8, 8, "factor",               "8x8  8 factors, fully observed"),
]


@dataclass
class Row:
    shape: str
    nx: int
    nz: int
    fk_single_ns: float
    fk_single_dt_ns: float | None
    fk_batch_ns: float
    cv2_single_ns: float | None
    speedup_batch_vs_cv2: float | None
    speedup_single_vs_cv2: float | None


def transition_for(nx: int, nz: int, kind: str) -> np.ndarray:
    """Realistic F matrix for each finance archetype."""
    f = np.eye(nx, dtype=np.float64)
    if kind == "constant-velocity":
        # F = [[I, dt*I], [0, I]] block form with dt=1
        if nx == 2 * nz:
            for i in range(nz):
                f[i, nz + i] = 1.0
    elif kind == "constant-acceleration":
        if nx == 3 * nz:
            for i in range(nz):
                f[i, nz + i] = 1.0
                f[i, 2 * nz + i] = 0.5
                f[nz + i, 2 * nz + i] = 1.0
    elif kind == "factor":
        # AR(1) on each factor with small persistence shock
        for i in range(nx):
            f[i, i] = 0.97
    elif kind == "random-walk":
        pass  # F = I
    return f


def measurement_for(nx: int, nz: int) -> np.ndarray:
    h = np.zeros((nz, nx), dtype=np.float64)
    for i in range(min(nx, nz)):
        h[i, i] = 1.0
    return h


def make_measurements(rng: np.random.Generator, nz: int, count: int) -> np.ndarray:
    base = np.linspace(1.0, 1.5, count)[:, None]
    noise = rng.normal(0.0, 0.05, (count, nz))
    return (base + noise).astype(np.float64)


def make_delta_t(rng: np.random.Generator, count: int) -> np.ndarray:
    return rng.uniform(0.5, 2.0, count).astype(np.float64)


def configure_fast_kalman(nx: int, nz: int, kind: str):
    F = transition_for(nx, nz, kind)
    H = measurement_for(nx, nz)
    kf = kalman.LinearKalmanFilter(nx, nz)
    kf.x = [0.0] * nx
    kf.P = np.eye(nx).reshape(-1) * 1.0
    kf.F = F.reshape(-1)
    kf.Q = (np.eye(nx) * 1e-3).reshape(-1)
    kf.H = H.reshape(-1)
    kf.R = (np.eye(nz) * 0.04).reshape(-1)
    return kf


def configure_cv(nx: int, nz: int, kind: str):
    cv_kf = cv2.KalmanFilter(nx, nz, 0, cv2.CV_64F)
    cv_kf.statePost = np.zeros((nx, 1), dtype=np.float64)
    cv_kf.errorCovPost = np.eye(nx, dtype=np.float64)
    cv_kf.transitionMatrix = transition_for(nx, nz, kind)
    cv_kf.processNoiseCov = (np.eye(nx) * 1e-3).astype(np.float64)
    cv_kf.measurementMatrix = measurement_for(nx, nz)
    cv_kf.measurementNoiseCov = (np.eye(nz) * 0.04).astype(np.float64)
    return cv_kf


def timed(fn, repeats: int) -> float:
    """Return best wall-clock nanoseconds across repeats."""
    timings = []
    for _ in range(repeats):
        was_gc = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter_ns()
            fn()
            t1 = time.perf_counter_ns()
        finally:
            if was_gc:
                gc.enable()
        timings.append(t1 - t0)
    return min(timings)


def bench_shape(nx: int, nz: int, kind: str, iters: int, repeats: int, rng) -> Row:
    zs = make_measurements(rng, nz, iters)
    dts = make_delta_t(rng, iters)

    # fast-kalman per-call (Python loop) — fixed F
    def fk_single_run():
        kf = configure_fast_kalman(nx, nz, kind)
        for i in range(iters):
            kf.update(zs[i])

    # fast-kalman per-call with varying dt (kinematic fast path).
    # measurement_variance kwarg only takes a scalar when nz==1; for larger nz the
    # filter's R matrix is already configured at construction, so we just vary dt.
    fk_single_dt_ns = None
    if kind in ("constant-velocity", "constant-acceleration"):
        dts_list = dts.tolist()
        zs_list = [zs[i] for i in range(iters)]
        if nz == 1:
            def fk_single_dt_run():
                kf = configure_fast_kalman(nx, nz, kind)
                for i in range(iters):
                    kf.update(zs_list[i], dts_list[i], 0.04)
        else:
            def fk_single_dt_run():
                kf = configure_fast_kalman(nx, nz, kind)
                for i in range(iters):
                    kf.update(zs_list[i], dts_list[i])
        fk_single_dt_ns = timed(fk_single_dt_run, repeats) / iters

    # fast-kalman batched
    def fk_batch_run():
        kf = configure_fast_kalman(nx, nz, kind)
        kf.update_many(zs)

    # OpenCV per-call (Python loop)
    cv2_single_ns = None
    if HAVE_CV2:
        zs_col = [zs[i].reshape(nz, 1) for i in range(iters)]

        def cv_run():
            cv_kf = configure_cv(nx, nz, kind)
            for i in range(iters):
                cv_kf.predict()
                cv_kf.correct(zs_col[i])

        cv2_single_ns = timed(cv_run, repeats) / iters

    fk_single_ns = timed(fk_single_run, repeats) / iters
    fk_batch_ns = timed(fk_batch_run, repeats) / iters

    speedup_batch = (cv2_single_ns / fk_batch_ns) if cv2_single_ns else None
    speedup_single = (cv2_single_ns / fk_single_ns) if cv2_single_ns else None

    return Row(
        shape=f"{nx}x{nz} {kind}",
        nx=nx,
        nz=nz,
        fk_single_ns=fk_single_ns,
        fk_single_dt_ns=fk_single_dt_ns,
        fk_batch_ns=fk_batch_ns,
        cv2_single_ns=cv2_single_ns,
        speedup_batch_vs_cv2=speedup_batch,
        speedup_single_vs_cv2=speedup_single,
    )


def fmt_ns(x: float | None) -> str:
    if x is None:
        return "      —"
    return f"{x:7.1f}"


def fmt_x(x: float | None) -> str:
    if x is None:
        return "    —"
    return f"{x:5.1f}x"


def print_table(rows: list[Row]) -> None:
    header_top = (
        f"{'shape':<48} "
        f"{'fk loop':>10}  "
        f"{'fk loop+dt':>11}  "
        f"{'fk many':>10}  "
        f"{'cv2 loop':>10}  "
        f"{'many vs cv2':>11}  "
        f"{'loop vs cv2':>11}"
    )
    header_sub = (
        f"{'':<48} "
        f"{'ns/iter':>10}  "
        f"{'ns/iter':>11}  "
        f"{'ns/iter':>10}  "
        f"{'ns/iter':>10}  "
        f"{'speedup':>11}  "
        f"{'speedup':>11}"
    )
    rule = "-" * len(header_top)
    print(header_top)
    print(header_sub)
    print(rule)
    for r in rows:
        print(
            f"{r.shape:<48} "
            f"{fmt_ns(r.fk_single_ns):>10}  "
            f"{fmt_ns(r.fk_single_dt_ns):>11}  "
            f"{fmt_ns(r.fk_batch_ns):>10}  "
            f"{fmt_ns(r.cv2_single_ns):>10}  "
            f"{fmt_x(r.speedup_batch_vs_cv2):>11}  "
            f"{fmt_x(r.speedup_single_vs_cv2):>11}"
        )
    print(rule)
    print(
        "Columns: 'fk loop' = kalman.update(z) in a Python for-loop.  "
        "'fk loop+dt' = kalman.update(z, dt, mvar) (kinematic fast path), CV/CA only.  "
        "'fk many' = kalman.update_many(zs) (C++-side loop).  "
        "'cv2 loop' = cv2.KalmanFilter predict+correct in a Python for-loop."
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iters", type=int, default=50_000,
                   help="Logical updates per timed run (default 50k)")
    p.add_argument("--repeats", type=int, default=5,
                   help="Timed repeats; best is reported (default 5)")
    p.add_argument("--format", choices=["table", "json"], default="table")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if not HAVE_CV2:
        print("warning: cv2 not installed; OpenCV columns will be blank.")
    rng = np.random.default_rng(args.seed)
    rows: list[Row] = []
    for nx, nz, kind, label in SHAPES:
        rows.append(bench_shape(nx, nz, kind, args.iters, args.repeats, rng))

    if args.format == "json":
        print(json.dumps([asdict(r) for r in rows], indent=2))
    else:
        print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
