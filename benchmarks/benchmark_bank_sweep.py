#!/usr/bin/env python3
"""Benchmark LinearKalmanFilterBank vs a per-filter Python loop, sweeping K.

For each K we time one pass of N ticks through K filters and compare:

    bank.update_many(zs, ...)
      vs
    for k in range(K):
        kfs[k].update_many(zs[:, k], ...)

Both run the identical math; the bank fuses the K loop into the C++ inner
kernels with SoA layout so per-symbol operations vectorize across K.
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np

import kalman


def bench(fn, repeats=3):
    fn()  # warmup
    times = []
    for _ in range(repeats):
        gc.disable()
        t = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - t)
        gc.enable()
    return min(times)


def configure_bank(K, x0, P0_diag, F, Q, H, R_per):
    bank = kalman.LinearKalmanFilterBank(2, 1, K)
    bank.x = np.asarray(x0).reshape(-1)
    P0 = np.tile(np.diag(P0_diag), (K, 1, 1))
    bank.P = P0.reshape(-1)
    bank.F = list(F.reshape(-1))
    bank.Q = list(Q.reshape(-1))
    bank.H = list(H.reshape(-1))
    bank.R = np.asarray(R_per).reshape(K, 1, 1).reshape(-1)
    return bank


def configure_singles(K, x0, P0_diag, F, Q, H, R_per):
    out = []
    for k in range(K):
        kf = kalman.LinearKalmanFilter(2, 1)
        kf.x = list(x0[k])
        kf.P = list(np.diag(P0_diag).reshape(-1))
        kf.F = list(F.reshape(-1))
        kf.Q = list(Q.reshape(-1))
        kf.H = list(H.reshape(-1))
        kf.R = [float(R_per[k])]
        out.append(kf)
    return out


def run_bench(N, K, seed=0):
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0, 1, (K, 2))
    P0_diag = [4.0, 1.0]
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.array([[1e-4, 0.0], [0.0, 1e-3]])
    H = np.array([[1.0, 0.0]])
    R_per = rng.uniform(0.1, 0.5, K)
    zs = rng.normal(0, 0.5, (N, K)) + np.arange(N).reshape(-1, 1) * 0.05

    # Bank path
    def bank_run():
        bank = configure_bank(K, x0, P0_diag, F, Q, H, R_per)
        bank.update_many(zs.reshape(-1))

    # Per-filter loop in Python
    def singles_run():
        singles = configure_singles(K, x0, P0_diag, F, Q, H, R_per)
        for k in range(K):
            singles[k].update_many(zs[:, k].copy())

    bank_ns = bench(bank_run)
    singles_ns = bench(singles_run)
    total_updates = N * K
    return {
        "K": K,
        "N": N,
        "bank_total_ms": bank_ns / 1e6,
        "singles_total_ms": singles_ns / 1e6,
        "bank_ns_per_update": bank_ns / total_updates,
        "singles_ns_per_update": singles_ns / total_updates,
        "speedup": singles_ns / bank_ns,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=10_000)
    parser.add_argument("--Ks", type=int, nargs="+", default=[10, 100, 1000, 10000])
    parser.add_argument("--format", choices=["table", "json"], default="table")
    args = parser.parse_args()

    results = [run_bench(args.N, K) for K in args.Ks]

    if args.format == "json":
        print(json.dumps(results, indent=2))
        return

    print(f"{'K':>6}  {'N':>8}  {'bank ms':>10}  {'singles ms':>12}  "
          f"{'bank ns/upd':>13}  {'singles ns/upd':>16}  {'speedup':>9}")
    print("-" * 95)
    for r in results:
        print(f"{r['K']:>6}  {r['N']:>8}  "
              f"{r['bank_total_ms']:>10.2f}  {r['singles_total_ms']:>12.2f}  "
              f"{r['bank_ns_per_update']:>13.1f}  {r['singles_ns_per_update']:>16.1f}  "
              f"{r['speedup']:>8.1f}x")


if __name__ == "__main__":
    main()
