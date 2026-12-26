# Build

## Python wheels

`pip install fast-kalman` pulls a `cp312-abi3-<plat>` wheel. ABI3 means one
wheel runs on every CPython ≥ 3.12 — no per-version `cp312-cp312` /
`cp313-cp313` matrix.

The wheel contains one `_core_<backend>` extension module per ISA tier the
target platform supports (see [Dispatch](dispatch.md)). At import time
`python/kalman/__init__.py` picks the best one for the host CPU via
`goblin-cpu-features`.

## Building from source

```sh
git clone …
cd fast-kalman
pip install --no-build-isolation .
```

`pip install` invokes scikit-build-core, which runs CMake under the hood. The
build is single-threaded by default — the templated bindings.cpp is heavy
enough that `-j N` can OOM on smaller machines. Increase `-j` only if you
have RAM to spare.

## CMake options

| Option | Default | Effect |
| --- | --- | --- |
| `KALMAN_BUILD_PYTHON` | `OFF` | Build the nanobind extension modules |
| `KALMAN_BUILD_TESTS` | `OFF` | Build the C++ smoke test |
| `KALMAN_TARGET_ARCH` | empty | `-march=<value>` for the C++ library (not the Python modules) |
| `CMAKE_BUILD_TYPE` | `Release` if not set | `Release` forces `-O3`; CMake's default for single-config generators is `""` which means `-O0` |

`KALMAN_TARGET_ARCH` accepts the standard GCC/Clang target names
(`x86-64-v3`, `x86-64-v4`, `haswell`, `znver4`, `neoverse-v1`, …). Do **not**
pass `native` if you intend to distribute the binary — `-march=native` bakes
in the build host's ISA. The Python wheel intentionally builds multiple
backends with `-march=` baked per backend, not `native`.

```sh
cmake -B build -DKALMAN_BUILD_PYTHON=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 1
```

## Multi-backend layout

`CMakeLists.txt` calls `kalman_add_backend(name, "-march=…")` once per ISA
tier. Each backend compiles the same `bindings.cpp` + `kalman.cpp` with a
unique `-march=` flag and a unique `KALMAN_MODULE_NAME` define so the
`NB_MODULE(name, m)` macro emits a different module name per build:

```
_core_generic        no -march=
_core_x86_avx        -march=sandybridge
_core_x86_avx2       -march=x86-64-v3
_core_x86_avx512     -march=x86-64-v4

_core_linux_aarch64_asimd  -march=armv8-a+simd
_core_linux_aarch64_sve    -march=armv8.2-a+sve

_core_macos_arm64_neon     -mcpu=apple-m1

_core_linux_loongarch64_lsx    -mlsx
_core_linux_loongarch64_lasx   -mlsx -mlasx

_core_linux_powerpc64_vsx      -mcpu=power8 -mvsx
```

Adding a new backend means a new `kalman_add_backend(...)` row in
`CMakeLists.txt` and a new `_BACKENDS` entry in `python/kalman/__init__.py`.

## abi3 (`Py_LIMITED_API`)

`nanobind_add_module(... STABLE_ABI ...)` and `requires-python = ">=3.12"` in
`pyproject.toml` together produce a `cp312-abi3-<plat>` wheel that runs on
3.12, 3.13, 3.14, … The wheel tag follows automatically from
`wheel.py-api = "cp312"` in `[tool.scikit-build]`.

The runtime cost is small (a couple of % slower nb::class_ dispatch at the
extreme microbenchmark scale) and the maintenance saving is large — one wheel
per platform instead of one per (CPython minor × platform).

## Platforms that don't ship on PyPI yet

LoongArch64 and ppc64le wheels are built and attached to GitHub Releases until
PyPI starts accepting those tags. Install from the release URL:

```sh
pip install https://github.com/…/releases/download/v0.3.0/fast_kalman-0.3.0-cp312-abi3-manylinux_2_28_loongarch64.whl
```

## Toolchain notes

- **GCC ≥ 13** (C++23 needed). Clang ≥ 16 also works.
- **MSVC**: builds, but no `-march=` knob is wired through; `Py_LIMITED_API`
  works the same way.
- **Loongson new-world** ships its own libstdc++; the CMakeLists static-links
  it via `-static-libstdc++ -static-libgcc` for the LoongArch backends.
- **POWER8**: pyenv-installed Python is the easiest path. The system Python
  has unrelated pyexpat issues on some distros.
