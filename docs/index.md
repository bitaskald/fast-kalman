# fast-kalman

Fixed-size C++23 Kalman filters with a nanobind Python binding. Same code
underlies both APIs; the Python layer is a thin wrapper, not a reimplementation.

## Project links

| Resource | Use it for |
| --- | --- |
| [Project homepage](https://fast-kalman.dev/) | Positioning, headline results, and a compact technical overview |
| [GitHub repository](https://github.com/bitaskald/fast-kalman) | Source, issues, examples, and reproducible benchmark harnesses |
| [PyPI package](https://pypi.org/project/fast-kalman/) | Binary wheels and release metadata |
| [Benchmark methods](benchmarks.md) | Full tables, commands, definitions, and caveats |

## What's in this documentation

| Page | Topic |
| --- | --- |
| [Getting started](getting-started.md) | Install, import, first filter |
| [Dispatch](dispatch.md) | Templated vs runtime-sized classes, ISA backends |
| [Python API](python-api.md) | Full Python API reference |
| [C++ API](cpp-api.md) | C++ API reference |
| [Filter catalog](filters.md) | The seven filter kinds and when to use each |
| [Smoother](smoother.md) | RTS smoother and `smooth_with_bands` |
| [Bank](bank.md) | `LinearKalmanFilterBank` for fan-out workloads |
| [Tuning](tuning.md) | Estimating filter parameters from data |
| [Build](build.md) | CMake options, multi-ISA wheels, abi3 |
| [Benchmarks](benchmarks.md) | Numbers vs OpenCV `cv::KalmanFilter` |

The [changelog](../CHANGELOG.md) at the repo root tracks API and performance
changes per release.

## What this library is for

Small fixed-size state-space estimation. The library specializes hard for tiny
matrices — `1×1` through `8×8` — and trades general-purpose flexibility for
about two orders of magnitude of headroom against `cv::KalmanFilter` on the
small shapes that dominate streaming finance, IMU sensor fusion, and per-pixel
tracking. If your `nx` is in the hundreds, use Eigen.

## API at a glance

```python
import kalman
kf = kalman.LinearKalmanFilter(nx=2, nz=1)
kf.H = [1.0, 0.0]
result = kf.update_many(measurements, delta_t=dts, record_states=True)
trajectory = result["states"]   # shape (N, 2), zero-copy numpy view
```

```cpp
#include <kalman/kalman.hpp>
kalman::LinearKalmanFilter<2, 1> kf;
kf.H = {{1.0, 0.0}};
for (double z : measurements) kf.update({z});
```

## Versioning + ABI

- v0.3.0 introduced multi-ISA wheels and `Py_LIMITED_API` (abi3): a single
  `cp312-abi3-<plat>` wheel runs on CPython 3.12, 3.13, 3.14, ... See
  [Build](build.md).
- The Python API is stable across the `0.3.x` line. The C++ headers are
  versioned by directory and follow `SameMajorVersion` compatibility.
