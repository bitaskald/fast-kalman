#include <kalman/kalman.hpp>
#include <kalman/bank.hpp>
#include <kalman/dynamic.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstddef>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;
namespace rk = kalman;

namespace {

constexpr std::size_t kMaxPythonDimension = 8;

template <std::size_t N>
std::vector<double> to_vector(const rk::Vec<N>& value) {
    std::vector<double> out(N);
    for (std::size_t i = 0; i < N; ++i) out[i] = value[i];
    return out;
}

template <std::size_t R, std::size_t C>
std::vector<double> to_vector(const rk::Mat<R, C>& value) {
    std::vector<double> out(R * C);
    for (std::size_t i = 0; i < R * C; ++i) out[i] = value.a[i];
    return out;
}

template <std::size_t N>
rk::Vec<N> to_vec(const std::vector<double>& value, const char* name) {
    if (value.size() != N) {
        throw nb::value_error((std::string(name) + " must have length " + std::to_string(N)).c_str());
    }
    rk::Vec<N> out{};
    for (std::size_t i = 0; i < N; ++i) out[i] = value[i];
    return out;
}

template <std::size_t R, std::size_t C>
rk::Mat<R, C> to_mat(const std::vector<double>& value, const char* name) {
    if (value.size() != R * C) {
        throw nb::value_error((std::string(name) + " must have length " + std::to_string(R * C)).c_str());
    }
    rk::Mat<R, C> out{};
    for (std::size_t i = 0; i < R * C; ++i) out.a[i] = value[i];
    return out;
}

std::vector<double> object_to_flat_vector(nb::handle value, std::size_t expected, const char* name) {
    std::vector<double> out;

    if (nb::ndarray_check(value)) {
        auto array = nb::cast<nb::ndarray<nb::numpy, const double, nb::c_contig>>(value);
        if (array.size() != expected) {
            throw nb::value_error((std::string(name) + " must have " + std::to_string(expected) + " values").c_str());
        }
        out.resize(expected);
        const double* data = array.data();
        for (std::size_t i = 0; i < expected; ++i) out[i] = data[i];
        return out;
    }

    nb::sequence seq = nb::cast<nb::sequence>(value);
    if (nb::len(seq) != expected) {
        throw nb::value_error((std::string(name) + " must have " + std::to_string(expected) + " values").c_str());
    }
    out.reserve(expected);
    for (std::size_t i = 0; i < expected; ++i) out.push_back(nb::cast<double>(seq[i]));
    return out;
}

std::vector<double> object_to_flat_vector(nb::handle value, const char* name) {
    std::vector<double> out;

    if (nb::ndarray_check(value)) {
        auto array = nb::cast<nb::ndarray<nb::numpy, const double, nb::c_contig>>(value);
        out.resize(array.size());
        const double* data = array.data();
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = data[i];
        return out;
    }

    nb::sequence seq = nb::cast<nb::sequence>(value);
    const std::size_t size = nb::len(seq);
    out.reserve(size);
    for (std::size_t i = 0; i < size; ++i) out.push_back(nb::cast<double>(seq[i]));
    if (out.empty()) throw nb::value_error((std::string(name) + " must not be empty").c_str());
    return out;
}

bool is_row_like(nb::handle value) {
    if (nb::ndarray_check(value)) return true;
    if (PyUnicode_Check(value.ptr()) || PyBytes_Check(value.ptr())) return false;
    if (PyNumber_Check(value.ptr())) return false;
    return PySequence_Check(value.ptr()) != 0;
}

std::pair<std::vector<double>, std::size_t> object_to_samples(nb::handle value, std::size_t nz) {
    if (nz == 0) throw nb::value_error("nz must be positive");

    if (nb::ndarray_check(value)) {
        auto flat = object_to_flat_vector(value, "data_points");
        if (flat.empty()) throw nb::value_error("data_points must not be empty");
        if (flat.size() % nz != 0) {
            throw nb::value_error(("flat data length must be divisible by nz=" + std::to_string(nz)).c_str());
        }
        const std::size_t count = flat.size() / nz;
        return {std::move(flat), count};
    }

    nb::sequence seq = nb::cast<nb::sequence>(value);
    const std::size_t size = nb::len(seq);
    if (size == 0) throw nb::value_error("data_points must not be empty");

    if (is_row_like(seq[0])) {
        std::vector<double> out;
        out.reserve(size * nz);
        for (std::size_t i = 0; i < size; ++i) {
            auto row = object_to_flat_vector(seq[i], nz, "data point");
            out.insert(out.end(), row.begin(), row.end());
        }
        return {std::move(out), size};
    }

    std::vector<double> out;
    out.reserve(size);
    for (std::size_t i = 0; i < size; ++i) out.push_back(nb::cast<double>(seq[i]));
    if (out.size() % nz != 0) {
        throw nb::value_error(("flat data length must be divisible by nz=" + std::to_string(nz)).c_str());
    }
    const std::size_t count = out.size() / nz;
    return {std::move(out), count};
}

void validate_delta_t_values(const std::vector<double>& delta_t, std::size_t sample_count) {
    if (delta_t.size() != sample_count) {
        throw nb::value_error("delta_t must have the same length as data_points");
    }
    for (const double value : delta_t) {
        if (!(value > 0.0) || !std::isfinite(value)) {
            throw nb::value_error("delta_t values must be finite and positive");
        }
    }
}

std::vector<double> object_to_delta_t(nb::handle value, std::size_t sample_count) {
    auto delta_t = object_to_flat_vector(value, "delta_t");
    validate_delta_t_values(delta_t, sample_count);
    return delta_t;
}

bool try_object_to_paired_samples(
    nb::handle value,
    std::size_t nz,
    std::vector<double>& samples,
    std::vector<double>& delta_t,
    std::size_t& sample_count) {
    if (nz == 0) throw nb::value_error("nz must be positive");

    if (nb::ndarray_check(value)) {
        auto array = nb::cast<nb::ndarray<nb::numpy, const double, nb::c_contig>>(value);
        if (array.ndim() != 2 || static_cast<std::size_t>(array.shape(1)) != nz + 1) return false;
        sample_count = static_cast<std::size_t>(array.shape(0));
        if (sample_count == 0) throw nb::value_error("data_points must not be empty");
        samples.reserve(sample_count * nz);
        delta_t.reserve(sample_count);
        const double* data = array.data();
        for (std::size_t row = 0; row < sample_count; ++row) {
            const std::size_t offset = row * (nz + 1);
            for (std::size_t col = 0; col < nz; ++col) samples.push_back(data[offset + col]);
            delta_t.push_back(data[offset + nz]);
        }
        validate_delta_t_values(delta_t, sample_count);
        return true;
    }

    nb::sequence seq = nb::cast<nb::sequence>(value);
    const std::size_t size = nb::len(seq);
    if (size == 0) throw nb::value_error("data_points must not be empty");
    if (!is_row_like(seq[0])) return false;

    nb::sequence first = nb::cast<nb::sequence>(seq[0]);
    if (nb::len(first) != 2) return false;
    const bool scalar_pair = nz == 1 && !is_row_like(first[0]);
    const bool sample_pair = is_row_like(first[0]);
    if (!scalar_pair && !sample_pair) return false;

    samples.reserve(size * nz);
    delta_t.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
        nb::sequence row = nb::cast<nb::sequence>(seq[i]);
        if (nb::len(row) != 2) throw nb::value_error("paired data points must have length 2");
        if (scalar_pair) {
            samples.push_back(nb::cast<double>(row[0]));
        } else {
            auto sample = object_to_flat_vector(row[0], nz, "paired data point value");
            samples.insert(samples.end(), sample.begin(), sample.end());
        }
        delta_t.push_back(nb::cast<double>(row[1]));
    }
    sample_count = size;
    validate_delta_t_values(delta_t, sample_count);
    return true;
}

std::tuple<std::vector<double>, std::vector<double>, std::size_t>
object_to_samples_and_delta_t(nb::handle data_points, nb::handle delta_t, std::size_t nz) {
    if (delta_t.ptr() != Py_None) {
        auto [flat_samples, sample_count] = object_to_samples(data_points, nz);
        return {std::move(flat_samples), object_to_delta_t(delta_t, sample_count), sample_count};
    }

    std::vector<double> paired_samples;
    std::vector<double> paired_delta_t;
    std::size_t paired_count = 0;
    if (try_object_to_paired_samples(data_points, nz, paired_samples, paired_delta_t, paired_count)) {
        return {std::move(paired_samples), std::move(paired_delta_t), paired_count};
    }

    auto [flat_samples, sample_count] = object_to_samples(data_points, nz);
    return {std::move(flat_samples), {}, sample_count};
}

nb::dict linear_recommendation_to_dict(const rk::LinearTuningRecommendation& value) {
    nb::dict out;
    out["model"] = value.model;
    out["x"] = value.x;
    out["P"] = value.P;
    out["F"] = value.F;
    out["Q"] = value.Q;
    out["H"] = value.H;
    out["R"] = value.R;
    out["P_diag"] = value.P_diag;
    out["Q_diag"] = value.Q_diag;
    out["R_diag"] = value.R_diag;
    return out;
}

template <std::size_t N>
rk::Vec<N> object_to_vec(nb::handle value, const char* name) {
    return to_vec<N>(object_to_flat_vector(value, N, name), name);
}

template <std::size_t R, std::size_t C>
rk::Mat<R, C> object_to_mat(nb::handle value, const char* name) {
    return to_mat<R, C>(object_to_flat_vector(value, R * C, name), name);
}

template <std::size_t N>
auto numpy_view(const rk::Vec<N>& value) {
    return nb::ndarray<nb::numpy, const double, nb::shape<N>, nb::c_contig>(
        value.data(), {N});
}

template <std::size_t R, std::size_t C>
auto numpy_view(const rk::Mat<R, C>& value) {
    return nb::ndarray<nb::numpy, const double, nb::shape<R, C>, nb::c_contig>(
        value.data(), {R, C});
}

// (Removed an earlier experiment with zero-copy nb::ndarray getters for kf.x,
// kf.P, etc. At these dimensions, constructing the nb::ndarray PyObject — its
// DLPack tensor metadata, reference_internal bookkeeping, dtype, shape, and
// strides — runs about 500 ns per call, which is *more* than the Python-list
// path it replaced (~80–200 ns for NX up to 8). The ndarray approach would
// only pay off at much larger N than this library targets, so the existing
// to_vector-based getters are kept.)

template <std::size_t R, std::size_t C>
auto numpy_view(const std::array<rk::Vec<C>, R>& values) {
    thread_local std::array<double, R * C> scratch{};
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < C; ++c) scratch[r * C + c] = values[r][c];
    }
    return nb::ndarray<nb::numpy, const double, nb::shape<R, C>, nb::c_contig>(
        scratch.data(), {R, C});
}

template <std::size_t NX, std::size_t NZ>
nb::dict stats_to_dict(const rk::UpdateStats<NX, NZ>& stats) {
    nb::dict out;
    out["innovation"] = to_vector(stats.innovation);
    out["S"] = to_vector(stats.S);
    out["K"] = to_vector(stats.K);
    out["nis"] = stats.nis;
    out["ok"] = stats.ok;
    return out;
}

// Lightweight wrapper around UpdateStats. Returned from update/correct/predict instead
// of a dict — attribute access (.ok, .nis, .innovation, .S, .K) and dict-style access
// (handle["ok"]) both work, but the underlying Python list/value for each field is only
// built when that field is read. Constructing the handle is ~5× cheaper than building
// the equivalent dict because no PyDict + 3 PyList + 5 PyDict_SetItem are required.
template <std::size_t NX, std::size_t NZ>
struct UpdateStatsHandle {
    rk::UpdateStats<NX, NZ> stats;
};

template <std::size_t NX, std::size_t NZ>
inline UpdateStatsHandle<NX, NZ> stats_to_handle(const rk::UpdateStats<NX, NZ>& s) noexcept {
    return UpdateStatsHandle<NX, NZ>{s};
}

template <std::size_t NX, std::size_t NZ>
void bind_update_stats(nb::module_& m) {
    using H = UpdateStatsHandle<NX, NZ>;
    const std::string name = "_UpdateStats_" + std::to_string(NX) + "_" + std::to_string(NZ);
    nb::class_<H>(m, name.c_str())
        .def_prop_ro("ok", [](const H& h) { return h.stats.ok; })
        .def_prop_ro("nis", [](const H& h) { return h.stats.nis; })
        .def_prop_ro("innovation", [](const H& h) { return to_vector(h.stats.innovation); })
        .def_prop_ro("S", [](const H& h) { return to_vector(h.stats.S); })
        .def_prop_ro("K", [](const H& h) { return to_vector(h.stats.K); })
        .def("__bool__", [](const H& h) { return h.stats.ok; })
        .def("__contains__", [](const H&, const std::string& key) {
            return key == "ok" || key == "nis" || key == "innovation"
                || key == "S" || key == "K";
        })
        .def("__getitem__", [](const H& h, const std::string& key) -> nb::object {
            if (key == "ok") return nb::cast(h.stats.ok);
            if (key == "nis") return nb::cast(h.stats.nis);
            if (key == "innovation") return nb::cast(to_vector(h.stats.innovation));
            if (key == "S") return nb::cast(to_vector(h.stats.S));
            if (key == "K") return nb::cast(to_vector(h.stats.K));
            throw nb::key_error(key.c_str());
        })
        .def("keys", [](const H&) {
            return std::vector<std::string>{"ok", "nis", "innovation", "S", "K"};
        })
        .def("get", [](const H& h, const std::string& key, nb::object dflt) -> nb::object {
            if (key == "ok") return nb::cast(h.stats.ok);
            if (key == "nis") return nb::cast(h.stats.nis);
            if (key == "innovation") return nb::cast(to_vector(h.stats.innovation));
            if (key == "S") return nb::cast(to_vector(h.stats.S));
            if (key == "K") return nb::cast(to_vector(h.stats.K));
            return dflt;
        }, "key"_a, "default"_a = nb::none())
        .def("to_dict", [](const H& h) { return stats_to_dict(h.stats); });
}

template <std::size_t NX, std::size_t NZ, class Fn>
nb::dict run_many(const std::vector<double>& measurements, bool return_stats, Fn&& fn) {
    if (measurements.size() % NZ != 0) {
        throw nb::value_error(("measurements length must be a multiple of " + std::to_string(NZ)).c_str());
    }

    nb::dict out;
    nb::list all_stats;
    bool ok = true;
    const std::size_t count = measurements.size() / NZ;

    for (std::size_t i = 0; i < count; ++i) {
        rk::Vec<NZ> z{};
        for (std::size_t j = 0; j < NZ; ++j) z[j] = measurements[i * NZ + j];
        auto stats = fn(z);
        ok = ok && stats.ok;
        if (return_stats) all_stats.append(stats_to_handle(stats));
    }

    out["count"] = count;
    out["ok"] = ok;
    if (return_stats) out["stats"] = std::move(all_stats);
    return out;
}

template <std::size_t NX, std::size_t NZ, class Fn>
nb::dict run_many(nb::handle measurements, bool return_stats, Fn&& fn) {
    const auto flat_measurements = object_to_flat_vector(measurements, "measurements");
    return run_many<NX, NZ>(flat_measurements, return_stats, std::forward<Fn>(fn));
}

// Pure-C++ variant of run_many that releases the GIL around the filter loop.
// Only safe when `fn` does no Python interaction (i.e. LinearKF/AdaptiveKF/RangeBearingEKF2D,
// NOT EKF/UKF/ENKF whose update_many calls back into Python per iteration).
// Falls back to the GIL-holding path when return_stats=true because building per-step Python objects needs the GIL.
template <std::size_t NX, std::size_t NZ, class Fn>
nb::dict run_many_no_gil(const std::vector<double>& measurements, bool return_stats, Fn&& fn) {
    if (measurements.size() % NZ != 0) {
        throw nb::value_error(("measurements length must be a multiple of " + std::to_string(NZ)).c_str());
    }
    if (return_stats) {
        return run_many<NX, NZ>(measurements, return_stats, std::forward<Fn>(fn));
    }

    bool ok = true;
    const std::size_t count = measurements.size() / NZ;
    {
        nb::gil_scoped_release release;
        for (std::size_t i = 0; i < count; ++i) {
            rk::Vec<NZ> z{};
            for (std::size_t j = 0; j < NZ; ++j) z[j] = measurements[i * NZ + j];
            auto stats = fn(z);
            ok = ok && stats.ok;
        }
    }
    nb::dict out;
    out["count"] = count;
    out["ok"] = ok;
    return out;
}

template <std::size_t NX, std::size_t NZ, class Fn>
nb::dict run_many_no_gil(nb::handle measurements, bool return_stats, Fn&& fn) {
    const auto flat_measurements = object_to_flat_vector(measurements, "measurements");
    return run_many_no_gil<NX, NZ>(flat_measurements, return_stats, std::forward<Fn>(fn));
}

void ensure_supported(std::size_t nx, std::size_t nz) {
    if (nx == 0 || nx > kMaxPythonDimension || nz == 0 || nz > kMaxPythonDimension) {
        throw nb::value_error("nx and nz must be in the range [1, 8]");
    }
}

template <std::size_t NX, std::size_t NZ>
void set_linear_delta_t(rk::LinearKalmanFilter<NX, NZ>& self, double dt) {
    if (!(dt > 0.0) || !std::isfinite(dt)) {
        throw nb::value_error("delta_t must be finite and positive");
    }
    if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
        self.set_delta_t(dt);
    } else {
        throw nb::value_error("delta_t updates require nx == 2*nz or nx == 3*nz");
    }
}

template <std::size_t N>
void validate_noise_matrix(const rk::Mat<N, N>& value, const char* name) {
    for (std::size_t i = 0; i < N * N; ++i) {
        if (!std::isfinite(value.a[i])) {
            throw nb::value_error((std::string(name) + " values must be finite").c_str());
        }
    }
    for (std::size_t i = 0; i < N; ++i) {
        if (!(value(i, i) > 0.0)) {
            throw nb::value_error((std::string(name) + " diagonal values must be positive").c_str());
        }
    }
}

template <std::size_t NX, std::size_t NZ>
void set_linear_measurement_noise(rk::LinearKalmanFilter<NX, NZ>& self,
                                  nb::object measurement_variance) {
    const bool have_variance = measurement_variance.ptr() != Py_None;
    if (have_variance) {
        if constexpr (NZ == 1) {
            if (PyNumber_Check(measurement_variance.ptr())) {
                const double variance = nb::cast<double>(measurement_variance);
                if (!(variance > 0.0) || !std::isfinite(variance)) {
                    throw nb::value_error("measurement_variance must be finite and positive");
                }
                self.R(0, 0) = variance;
                return;
            }
        }
        auto value = object_to_mat<NZ, NZ>(measurement_variance, "measurement_variance");
        validate_noise_matrix(value, "measurement_variance");
        self.R = value;
    }
}

template <std::size_t NX, std::size_t NZ>
void bind_linear(nb::module_& m) {
    using T = rk::LinearKalmanFilter<NX, NZ>;
    const std::string name = "_LinearKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ);
    auto cls = nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("x", [](const T& self) { return to_vector(self.x); },
                     [](T& self, const std::vector<double>& value) { self.x = to_vec<NX>(value, "x"); })
        .def_prop_rw("P", [](const T& self) { return to_vector(self.P); },
                     [](T& self, const std::vector<double>& value) { self.P = to_mat<NX, NX>(value, "P"); })
        .def_prop_rw("F", [](const T& self) { return to_vector(self.F); },
                     [](T& self, const std::vector<double>& value) { self.F = to_mat<NX, NX>(value, "F"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.Q); },
                     [](T& self, const std::vector<double>& value) { self.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("H", [](const T& self) { return to_vector(self.H); },
                     [](T& self, const std::vector<double>& value) { self.H = to_mat<NZ, NX>(value, "H"); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.R); },
                     [](T& self, const std::vector<double>& value) { self.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_ro("last", [](const T& self) { return stats_to_handle(self.last); })
        .def("predict", [](T& self, nb::object delta_t) {
            if (delta_t.ptr() != Py_None) set_linear_delta_t(self, nb::cast<double>(delta_t));
            self.predict();
        }, "delta_t"_a = nb::none())
        .def("correct", [](T& self, nb::object z, double eps) {
            return stats_to_handle(self.correct(object_to_vec<NZ>(z, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](T& self, nb::object z, nb::object delta_t, nb::object measurement_variance,
                          double eps) {
            if (delta_t.ptr() != Py_None) set_linear_delta_t(self, nb::cast<double>(delta_t));
            set_linear_measurement_noise(self, measurement_variance);
            return stats_to_handle(self.update(object_to_vec<NZ>(z, "z"), eps));
        }, "z"_a, "delta_t"_a = nb::none(), "measurement_variance"_a = nb::none(),
           "eps"_a = rk::kDefaultEps)
        .def("correct_many", [](T& self, nb::object measurements, bool return_stats, double eps) {
            auto out = run_many_no_gil<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                return self.correct(z, eps);
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self,
                               nb::object measurements,
                               nb::object delta_t,
                               nb::object measurement_variance,
                               bool record_states,
                               bool return_stats,
                               double eps) -> nb::dict {
            // -- parse measurements --
            auto flat_z = object_to_flat_vector(measurements, "measurements");
            if (flat_z.size() % NZ != 0) {
                throw nb::value_error(("measurements length must be a multiple of " + std::to_string(NZ)).c_str());
            }
            const std::size_t N = flat_z.size() / NZ;

            // -- parse per-tick delta_t --
            const bool have_dt = delta_t.ptr() != Py_None;
            std::vector<double> dts;
            if (have_dt) {
                if constexpr (!(NX == 2 * NZ || NX == 3 * NZ)) {
                    throw nb::value_error("per-tick delta_t requires nx == 2*nz or nx == 3*nz");
                }
                dts = object_to_flat_vector(delta_t, "delta_t");
                if (dts.size() != N) {
                    throw nb::value_error("delta_t length must match number of measurements");
                }
                for (const double v : dts) {
                    if (!(v > 0.0) || !std::isfinite(v)) {
                        throw nb::value_error("delta_t values must be finite and positive");
                    }
                }
            }

            // -- parse per-tick measurement_variance --
            const bool have_mvar = measurement_variance.ptr() != Py_None;
            std::vector<double> mvars;
            if (have_mvar) {
                mvars = object_to_flat_vector(measurement_variance, "measurement_variance");
                const std::size_t expected = (NZ == 1) ? N : (N * NZ * NZ);
                if (mvars.size() != expected) {
                    throw nb::value_error(
                        ("measurement_variance length must be " + std::to_string(expected) +
                         " (one scalar per tick when nz=1, otherwise nz*nz per tick)").c_str());
                }
            }

            // -- allocate state-trajectory buffer (GIL held) --
            double* state_buf = nullptr;
            nb::object states_array;
            if (record_states && N > 0) {
                state_buf = new double[N * NX];
                nb::capsule deleter(state_buf, [](void* p) noexcept {
                    delete[] reinterpret_cast<double*>(p);
                });
                states_array = nb::cast(
                    nb::ndarray<nb::numpy, double, nb::c_contig>(state_buf, {N, NX}, deleter));
            }

            // -- run filter loop --
            bool ok = true;
            nb::list all_stats;

            auto step = [&](std::size_t i) -> rk::UpdateStats<NX, NZ> {
                rk::Vec<NZ> z{};
                for (std::size_t j = 0; j < NZ; ++j) z[j] = flat_z[i * NZ + j];
                if (have_mvar) {
                    if constexpr (NZ == 1) {
                        self.R(0, 0) = mvars[i];
                    } else {
                        for (std::size_t r = 0; r < NZ; ++r)
                            for (std::size_t c = 0; c < NZ; ++c)
                                self.R(r, c) = mvars[i * NZ * NZ + r * NZ + c];
                    }
                }
                rk::UpdateStats<NX, NZ> stats{};
                if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
                    stats = have_dt ? self.update(z, dts[i], eps) : self.update(z, eps);
                } else {
                    stats = self.update(z, eps);
                }
                ok = ok && stats.ok;
                if (record_states) {
                    for (std::size_t j = 0; j < NX; ++j) state_buf[i * NX + j] = self.x[j];
                }
                return stats;
            };

            if (return_stats) {
                // Stats list requires the GIL; cannot release.
                for (std::size_t i = 0; i < N; ++i) {
                    all_stats.append(stats_to_handle(step(i)));
                }
            } else {
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < N; ++i) {
                    (void) step(i);
                }
            }

            // -- build result (GIL held) --
            nb::dict out;
            out["count"] = N;
            out["ok"] = ok;
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            if (record_states) out["states"] = states_array;
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "delta_t"_a = nb::none(), "measurement_variance"_a = nb::none(),
           "record_states"_a = false, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);

    cls.def("smooth", [](T& self,
                         nb::object measurements,
                         nb::object delta_t,
                         nb::object measurement_variance,
                         bool record_covariances,
                         double eps) -> nb::dict {
        // -- parse measurements --
        auto flat_z = object_to_flat_vector(measurements, "measurements");
        if (flat_z.size() % NZ != 0) {
            throw nb::value_error(("measurements length must be a multiple of " + std::to_string(NZ)).c_str());
        }
        const std::size_t N = flat_z.size() / NZ;
        if (N == 0) throw nb::value_error("smooth() requires at least one measurement");

        // -- parse per-tick delta_t --
        const bool have_dt = delta_t.ptr() != Py_None;
        std::vector<double> dts;
        if (have_dt) {
            if constexpr (!(NX == 2 * NZ || NX == 3 * NZ)) {
                throw nb::value_error("per-tick delta_t requires nx == 2*nz or nx == 3*nz");
            }
            dts = object_to_flat_vector(delta_t, "delta_t");
            if (dts.size() != N) throw nb::value_error("delta_t length must match number of measurements");
            for (const double v : dts) {
                if (!(v > 0.0) || !std::isfinite(v)) {
                    throw nb::value_error("delta_t values must be finite and positive");
                }
            }
        }

        // -- parse per-tick measurement_variance --
        const bool have_mvar = measurement_variance.ptr() != Py_None;
        std::vector<double> mvars;
        if (have_mvar) {
            mvars = object_to_flat_vector(measurement_variance, "measurement_variance");
            const std::size_t expected = (NZ == 1) ? N : (N * NZ * NZ);
            if (mvars.size() != expected) {
                throw nb::value_error(
                    ("measurement_variance length must be " + std::to_string(expected) +
                     " (one scalar per tick when nz=1, otherwise nz*nz per tick)").c_str());
            }
        }

        // -- output buffers (GIL held) --
        double* filt_x_buf = new double[N * NX];
        double* smooth_x_buf = new double[N * NX];
        nb::capsule fx_del(filt_x_buf, [](void* p) noexcept { delete[] reinterpret_cast<double*>(p); });
        nb::capsule sx_del(smooth_x_buf, [](void* p) noexcept { delete[] reinterpret_cast<double*>(p); });
        nb::object filtered_states_arr = nb::cast(
            nb::ndarray<nb::numpy, double, nb::c_contig>(filt_x_buf, {N, NX}, fx_del));
        nb::object smoothed_states_arr = nb::cast(
            nb::ndarray<nb::numpy, double, nb::c_contig>(smooth_x_buf, {N, NX}, sx_del));

        nb::object filtered_covs_arr;
        nb::object smoothed_covs_arr;
        double* filt_P_buf = nullptr;
        double* smooth_P_buf = nullptr;
        if (record_covariances) {
            filt_P_buf = new double[N * NX * NX];
            smooth_P_buf = new double[N * NX * NX];
            nb::capsule fp_del(filt_P_buf, [](void* p) noexcept { delete[] reinterpret_cast<double*>(p); });
            nb::capsule sp_del(smooth_P_buf, [](void* p) noexcept { delete[] reinterpret_cast<double*>(p); });
            filtered_covs_arr = nb::cast(
                nb::ndarray<nb::numpy, double, nb::c_contig>(filt_P_buf, {N, NX, NX}, fp_del));
            smoothed_covs_arr = nb::cast(
                nb::ndarray<nb::numpy, double, nb::c_contig>(smooth_P_buf, {N, NX, NX}, sp_del));
        }

        // -- internal storage for predicted (x_t^p, P_t^p) and filtered P (always needed for backward pass) --
        std::vector<rk::Vec<NX>> pred_x_store(N);
        std::vector<rk::Mat<NX, NX>> pred_P_store(N);
        std::vector<rk::Mat<NX, NX>> filt_P_store(N);

        bool ok = true;
        // Save F so we can restore after possible mutations from set_delta_t / predict_kinematic.
        const rk::Mat<NX, NX> saved_F = self.F;

        {
            nb::gil_scoped_release release;

            // -- forward pass --
            for (std::size_t i = 0; i < N; ++i) {
                rk::Vec<NZ> z{};
                for (std::size_t j = 0; j < NZ; ++j) z[j] = flat_z[i * NZ + j];
                if (have_mvar) {
                    if constexpr (NZ == 1) {
                        self.R(0, 0) = mvars[i];
                    } else {
                        for (std::size_t r = 0; r < NZ; ++r)
                            for (std::size_t c = 0; c < NZ; ++c)
                                self.R(r, c) = mvars[i * NZ * NZ + r * NZ + c];
                    }
                }

                if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
                    if (have_dt) self.predict_kinematic(dts[i]);
                    else self.predict();
                } else {
                    self.predict();
                }

                pred_x_store[i] = self.x;
                pred_P_store[i] = self.P;

                auto stats = self.correct(z, eps);
                if (!stats.ok) { ok = false; }
                filt_P_store[i] = self.P;

                for (std::size_t j = 0; j < NX; ++j) filt_x_buf[i * NX + j] = self.x[j];
                if (record_covariances) {
                    for (std::size_t j = 0; j < NX * NX; ++j)
                        filt_P_buf[i * NX * NX + j] = self.P.a[j];
                }
            }

            // -- backward pass --
            if (ok) {
                // Seed at t = N - 1: smoothed equals filtered.
                rk::Vec<NX> smooth_x_t{};
                for (std::size_t j = 0; j < NX; ++j) smooth_x_t[j] = filt_x_buf[(N - 1) * NX + j];
                rk::Mat<NX, NX> smooth_P_t = filt_P_store[N - 1];

                for (std::size_t j = 0; j < NX; ++j) smooth_x_buf[(N - 1) * NX + j] = smooth_x_t[j];
                if (record_covariances) {
                    for (std::size_t j = 0; j < NX * NX; ++j)
                        smooth_P_buf[(N - 1) * NX * NX + j] = smooth_P_t.a[j];
                }

                for (std::size_t i = N - 1; i > 0; --i) {
                    const std::size_t t = i - 1;

                    // F used for the t -> i predict
                    if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
                        if (have_dt) self.set_delta_t(dts[i]);
                    }
                    const rk::Mat<NX, NX>& F_t1 = self.F;

                    rk::Vec<NX> filt_x_t{};
                    for (std::size_t j = 0; j < NX; ++j) filt_x_t[j] = filt_x_buf[t * NX + j];

                    rk::Vec<NX> new_smooth_x{};
                    rk::Mat<NX, NX> new_smooth_P{};
                    if (!rk::rts_smooth_step(filt_x_t, filt_P_store[t],
                                              pred_x_store[i], pred_P_store[i],
                                              smooth_x_t, smooth_P_t,
                                              F_t1,
                                              new_smooth_x, new_smooth_P,
                                              eps)) {
                        ok = false;
                        break;
                    }
                    smooth_x_t = new_smooth_x;
                    smooth_P_t = new_smooth_P;

                    for (std::size_t j = 0; j < NX; ++j) smooth_x_buf[t * NX + j] = smooth_x_t[j];
                    if (record_covariances) {
                        for (std::size_t j = 0; j < NX * NX; ++j)
                            smooth_P_buf[t * NX * NX + j] = smooth_P_t.a[j];
                    }
                }
            }
        }

        // Restore F to its pre-call value (forward pass and backward pass may both have mutated it).
        self.F = saved_F;

        nb::dict out;
        out["count"] = N;
        out["ok"] = ok;
        out["filtered_states"] = filtered_states_arr;
        out["smoothed_states"] = smoothed_states_arr;
        if (record_covariances) {
            out["filtered_covariances"] = filtered_covs_arr;
            out["smoothed_covariances"] = smoothed_covs_arr;
        }
        return out;
    }, "measurements"_a, "delta_t"_a = nb::none(), "measurement_variance"_a = nb::none(),
       "record_covariances"_a = false, "eps"_a = rk::kDefaultEps);

    if constexpr (NZ == 1) {
        cls.def("correct_scalar", [](T& self, double z, nb::object h, double r, double eps) {
            return stats_to_handle(self.correct_scalar(z, object_to_vec<NX>(h, "h"), r, eps));
        }, "z"_a, "h"_a, "r"_a, "eps"_a = rk::kDefaultEps);
    }
}

template <std::size_t NX, std::size_t NZ>
void bind_ekf(nb::module_& m) {
    using T = rk::ExtendedKalmanFilter<NX, NZ>;
    const std::string name = "_ExtendedKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ);
    nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("x", [](const T& self) { return to_vector(self.x); },
                     [](T& self, const std::vector<double>& value) { self.x = to_vec<NX>(value, "x"); })
        .def_prop_rw("P", [](const T& self) { return to_vector(self.P); },
                     [](T& self, const std::vector<double>& value) { self.P = to_mat<NX, NX>(value, "P"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.Q); },
                     [](T& self, const std::vector<double>& value) { self.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.R); },
                     [](T& self, const std::vector<double>& value) { self.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_ro("last", [](const T& self) { return stats_to_handle(self.last); })
        .def("predict", [](T& self, nb::callable transition, nb::callable jacobian) {
            self.predict(
                [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                [&](const rk::Vec<NX>& x) { return object_to_mat<NX, NX>(jacobian(numpy_view(x)), "transition jacobian result"); });
        }, "transition"_a, "jacobian"_a)
        .def("correct", [](T& self, nb::object z, nb::callable measurement, nb::callable jacobian, double eps) {
            auto stats = self.correct(
                object_to_vec<NZ>(z, "z"),
                [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                [&](const rk::Vec<NX>& x) { return object_to_mat<NZ, NX>(jacobian(numpy_view(x)), "measurement jacobian result"); },
                eps);
            return stats_to_handle(stats);
        }, "z"_a, "measurement"_a, "jacobian"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self, nb::object measurements, nb::callable transition, nb::callable transition_jacobian,
                               nb::callable measurement, nb::callable measurement_jacobian, bool return_stats, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                self.predict(
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                    [&](const rk::Vec<NX>& x) { return object_to_mat<NX, NX>(transition_jacobian(numpy_view(x)), "transition jacobian result"); });
                return self.correct(
                    z,
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                    [&](const rk::Vec<NX>& x) { return object_to_mat<NZ, NX>(measurement_jacobian(numpy_view(x)), "measurement jacobian result"); },
                    eps);
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition"_a, "transition_jacobian"_a, "measurement"_a, "measurement_jacobian"_a,
           "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

template <std::size_t NX, std::size_t NZ>
void bind_iterated_ekf(nb::module_& m) {
    using T = rk::IteratedExtendedKalmanFilter<NX, NZ>;
    const std::string name = "_IteratedExtendedKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ);
    nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("x", [](const T& self) { return to_vector(self.x); },
                     [](T& self, const std::vector<double>& value) { self.x = to_vec<NX>(value, "x"); })
        .def_prop_rw("P", [](const T& self) { return to_vector(self.P); },
                     [](T& self, const std::vector<double>& value) { self.P = to_mat<NX, NX>(value, "P"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.Q); },
                     [](T& self, const std::vector<double>& value) { self.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.R); },
                     [](T& self, const std::vector<double>& value) { self.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_ro("last", [](const T& self) { return stats_to_handle(self.last); })
        .def("predict", [](T& self, nb::callable transition, nb::callable jacobian) {
            self.predict(
                [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                [&](const rk::Vec<NX>& x) { return object_to_mat<NX, NX>(jacobian(numpy_view(x)), "transition jacobian result"); });
        }, "transition"_a, "jacobian"_a)
        .def("correct", [](T& self, nb::object z, nb::callable measurement, nb::callable jacobian,
                           std::size_t max_iterations, double tolerance, double eps) {
            auto stats = self.correct(
                object_to_vec<NZ>(z, "z"),
                [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                [&](const rk::Vec<NX>& x) { return object_to_mat<NZ, NX>(jacobian(numpy_view(x)), "measurement jacobian result"); },
                max_iterations, tolerance, eps);
            return stats_to_handle(stats);
        }, "z"_a, "measurement"_a, "jacobian"_a, "max_iterations"_a = 5, "tolerance"_a = 1.0e-10, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self, nb::object measurements, nb::callable transition, nb::callable transition_jacobian,
                               nb::callable measurement, nb::callable measurement_jacobian,
                               std::size_t max_iterations, double tolerance, bool return_stats, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                self.predict(
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                    [&](const rk::Vec<NX>& x) { return object_to_mat<NX, NX>(transition_jacobian(numpy_view(x)), "transition jacobian result"); });
                return self.correct(
                    z,
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                    [&](const rk::Vec<NX>& x) { return object_to_mat<NZ, NX>(measurement_jacobian(numpy_view(x)), "measurement jacobian result"); },
                    max_iterations, tolerance, eps);
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition"_a, "transition_jacobian"_a, "measurement"_a, "measurement_jacobian"_a,
           "max_iterations"_a = 5, "tolerance"_a = 1.0e-10, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

template <std::size_t NX, std::size_t NZ>
bool ukf_predict_batch(rk::UnscentedKalmanFilter<NX, NZ>& self, nb::callable transition_batch, double jitter) {
    using T = rk::UnscentedKalmanFilter<NX, NZ>;
    std::array<rk::Vec<NX>, T::SigmaCount> sigma{};
    if (!self.sigma_points(sigma, jitter)) return false;
    auto flat = object_to_flat_vector(transition_batch(numpy_view<T::SigmaCount, NX>(sigma)), T::SigmaCount * NX, "transition_batch result");

    std::array<rk::Vec<NX>, T::SigmaCount> propagated{};
    rk::Vec<NX> mean{};
    for (std::size_t i = 0; i < T::SigmaCount; ++i) {
        for (std::size_t j = 0; j < NX; ++j) propagated[i][j] = flat[i * NX + j];
        mean += propagated[i] * self.wm(i);
    }

    rk::Mat<NX, NX> cov = self.Q;
    for (std::size_t i = 0; i < T::SigmaCount; ++i) {
        const rk::Vec<NX> dx = propagated[i] - mean;
        cov += rk::outer(dx, dx) * self.wc(i);
    }
    self.x = mean;
    self.P = cov;
    rk::symmetrize(self.P);
    rk::floor_diagonal(self.P);
    return true;
}

template <std::size_t NX, std::size_t NZ>
rk::UpdateStats<NX, NZ> ukf_correct_batch(rk::UnscentedKalmanFilter<NX, NZ>& self,
                                           const rk::Vec<NZ>& z,
                                           nb::callable measurement_batch,
                                           double jitter,
                                           double eps) {
    using T = rk::UnscentedKalmanFilter<NX, NZ>;
    rk::UpdateStats<NX, NZ> stats{};
    std::array<rk::Vec<NX>, T::SigmaCount> sigma{};
    if (!self.sigma_points(sigma, jitter)) { stats.ok = false; return stats; }

    auto flat = object_to_flat_vector(measurement_batch(numpy_view<T::SigmaCount, NX>(sigma)), T::SigmaCount * NZ, "measurement_batch result");
    std::array<rk::Vec<NZ>, T::SigmaCount> zsigma{};
    rk::Vec<NZ> zmean{};
    for (std::size_t i = 0; i < T::SigmaCount; ++i) {
        for (std::size_t j = 0; j < NZ; ++j) zsigma[i][j] = flat[i * NZ + j];
        zmean += zsigma[i] * self.wm(i);
    }

    rk::Mat<NZ, NZ> S = self.R;
    rk::Mat<NX, NZ> Pxz{};
    for (std::size_t i = 0; i < T::SigmaCount; ++i) {
        const rk::Vec<NX> dx = sigma[i] - self.x;
        const rk::Vec<NZ> dz = zsigma[i] - zmean;
        S += rk::outer(dz, dz) * self.wc(i);
        Pxz += rk::outer(dx, dz) * self.wc(i);
    }
    rk::symmetrize(S);

    rk::Mat<NZ, NZ> Sinv{};
    if (!rk::inverse(S, Sinv, eps)) { stats.ok = false; return stats; }
    stats.K = Pxz * Sinv;
    stats.innovation = z - zmean;
    stats.S = S;
    self.x += stats.K * stats.innovation;
    const rk::Mat<NX, NZ> KS = stats.K * S;
    self.P -= rk::mul_AB_T(KS, stats.K);
    rk::symmetrize(self.P);
    rk::floor_diagonal(self.P);
    stats.nis = rk::dot(stats.innovation, Sinv * stats.innovation);
    stats.ok = true;
    self.last = stats;
    return stats;
}

template <std::size_t NX, std::size_t NZ>
void bind_ukf(nb::module_& m) {
    using T = rk::UnscentedKalmanFilter<NX, NZ>;
    const std::string name = "_UnscentedKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ);
    nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("x", [](const T& self) { return to_vector(self.x); },
                     [](T& self, const std::vector<double>& value) { self.x = to_vec<NX>(value, "x"); })
        .def_prop_rw("P", [](const T& self) { return to_vector(self.P); },
                     [](T& self, const std::vector<double>& value) { self.P = to_mat<NX, NX>(value, "P"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.Q); },
                     [](T& self, const std::vector<double>& value) { self.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.R); },
                     [](T& self, const std::vector<double>& value) { self.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_rw("alpha", [](const T& self) { return self.params.alpha; }, [](T& self, double value) { self.params.alpha = value; })
        .def_prop_rw("beta", [](const T& self) { return self.params.beta; }, [](T& self, double value) { self.params.beta = value; })
        .def_prop_rw("kappa", [](const T& self) { return self.params.kappa; }, [](T& self, double value) { self.params.kappa = value; })
        .def_prop_ro("last", [](const T& self) { return stats_to_handle(self.last); })
        .def("predict", [](T& self, nb::callable transition, double jitter) {
            return self.predict(
                [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                jitter);
        }, "transition"_a, "jitter"_a = rk::kDefaultJitter)
        .def("correct", [](T& self, nb::object z, nb::callable measurement, double jitter, double eps) {
            auto stats = self.correct(
                object_to_vec<NZ>(z, "z"),
                [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                jitter, eps);
            return stats_to_handle(stats);
        }, "z"_a, "measurement"_a, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self, nb::object measurements, nb::callable transition, nb::callable measurement,
                               bool return_stats, double jitter, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                const bool predicted = self.predict(
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); },
                    jitter);
                auto stats = self.correct(
                    z,
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                    jitter, eps);
                stats.ok = stats.ok && predicted;
                self.last = stats;
                return stats;
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition"_a, "measurement"_a, "return_stats"_a = false,
           "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        .def("predict_batch", [](T& self, nb::callable transition_batch, double jitter) {
            return ukf_predict_batch(self, transition_batch, jitter);
        }, "transition_batch"_a, "jitter"_a = rk::kDefaultJitter)
        .def("correct_batch", [](T& self, nb::object z, nb::callable measurement_batch, double jitter, double eps) {
            return stats_to_handle(ukf_correct_batch(self, object_to_vec<NZ>(z, "z"), measurement_batch, jitter, eps));
        }, "z"_a, "measurement_batch"_a, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        .def("update_many_batch", [](T& self, nb::object measurements, nb::callable transition_batch, nb::callable measurement_batch,
                                     bool return_stats, double jitter, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                const bool predicted = ukf_predict_batch(self, transition_batch, jitter);
                auto stats = ukf_correct_batch(self, z, measurement_batch, jitter, eps);
                stats.ok = stats.ok && predicted;
                self.last = stats;
                return stats;
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition_batch"_a, "measurement_batch"_a, "return_stats"_a = false,
           "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps);
}

template <std::size_t NX, std::size_t NZ>
void bind_adaptive(nb::module_& m) {
    using T = rk::AdaptiveKalmanFilter<NX, NZ>;
    const std::string name = "_AdaptiveKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ);
    nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("x", [](const T& self) { return to_vector(self.kf.x); },
                     [](T& self, const std::vector<double>& value) { self.kf.x = to_vec<NX>(value, "x"); })
        .def_prop_rw("P", [](const T& self) { return to_vector(self.kf.P); },
                     [](T& self, const std::vector<double>& value) { self.kf.P = to_mat<NX, NX>(value, "P"); })
        .def_prop_rw("F", [](const T& self) { return to_vector(self.kf.F); },
                     [](T& self, const std::vector<double>& value) { self.kf.F = to_mat<NX, NX>(value, "F"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.kf.Q); },
                     [](T& self, const std::vector<double>& value) { self.kf.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("H", [](const T& self) { return to_vector(self.kf.H); },
                     [](T& self, const std::vector<double>& value) { self.kf.H = to_mat<NZ, NX>(value, "H"); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.kf.R); },
                     [](T& self, const std::vector<double>& value) { self.kf.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_rw("forgetting", [](const T& self) { return self.options.forgetting; }, [](T& self, double value) { self.options.forgetting = value; })
        .def_prop_rw("min_variance", [](const T& self) { return self.options.min_variance; }, [](T& self, double value) { self.options.min_variance = value; })
        .def_prop_rw("adapt_R", [](const T& self) { return self.options.adapt_R; }, [](T& self, bool value) { self.options.adapt_R = value; })
        .def_prop_rw("diagonal_R_only", [](const T& self) { return self.options.diagonal_R_only; }, [](T& self, bool value) { self.options.diagonal_R_only = value; })
        .def_prop_rw("adapt_Q_from_state_correction", [](const T& self) { return self.options.adapt_Q_from_state_correction; }, [](T& self, bool value) { self.options.adapt_Q_from_state_correction = value; })
        .def("predict", [](T& self) { self.predict(); })
        .def("correct", [](T& self, nb::object z, double eps) {
            return stats_to_handle(self.correct(object_to_vec<NZ>(z, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](T& self, nb::object z, double eps) {
            return stats_to_handle(self.update(object_to_vec<NZ>(z, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("correct_many", [](T& self, nb::object measurements, bool return_stats, double eps) {
            auto out = run_many_no_gil<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                return self.correct(z, eps);
            });
            out["x"] = to_vector(self.kf.x);
            out["P"] = to_vector(self.kf.P);
            return out;
        }, "measurements"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self, nb::object measurements, bool return_stats, double eps) {
            auto out = run_many_no_gil<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                return self.update(z, eps);
            });
            out["x"] = to_vector(self.kf.x);
            out["P"] = to_vector(self.kf.P);
            return out;
        }, "measurements"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

template <std::size_t NX, std::size_t NZ>
rk::UpdateStats<NX, NZ> enkf_correct_deterministic_batch(rk::EnsembleKalmanFilter<NX, NZ, 8>& self,
                                                          const rk::Vec<NZ>& z,
                                                          nb::callable measurement_batch,
                                                          double eps) {
    rk::UpdateStats<NX, NZ> stats{};
    auto flat = object_to_flat_vector(measurement_batch(numpy_view<8, NX>(self.members)), 8 * NZ, "measurement_batch result");
    std::array<rk::Vec<NZ>, 8> y_members{};
    rk::Vec<NZ> y_mean{};
    constexpr double inv_n = 1.0 / 8.0;
    constexpr double inv_nm1 = 1.0 / 7.0;

    for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t j = 0; j < NZ; ++j) y_members[i][j] = flat[i * NZ + j];
        y_mean += y_members[i] * inv_n;
    }

    rk::Mat<NX, NZ> Pxy{};
    rk::Mat<NZ, NZ> Pyy = self.R;
    for (std::size_t i = 0; i < 8; ++i) {
        const rk::Vec<NX> dx = self.members[i] - self.x;
        const rk::Vec<NZ> dy = y_members[i] - y_mean;
        Pxy += rk::outer(dx, dy) * inv_nm1;
        Pyy += rk::outer(dy, dy) * inv_nm1;
    }
    rk::symmetrize(Pyy);

    rk::Mat<NZ, NZ> PyyInv{};
    if (!rk::inverse(Pyy, PyyInv, eps)) { stats.ok = false; return stats; }
    stats.K = Pxy * PyyInv;
    stats.innovation = z - y_mean;
    stats.S = Pyy;

    for (std::size_t i = 0; i < 8; ++i) {
        self.members[i] += stats.K * (z - y_members[i]);
    }

    self.recompute_mean_covariance();
    stats.nis = rk::dot(stats.innovation, PyyInv * stats.innovation);
    stats.ok = true;
    self.last = stats;
    return stats;
}

template <std::size_t NX, std::size_t NZ>
void bind_enkf8(nb::module_& m) {
    using T = rk::EnsembleKalmanFilter<NX, NZ, 8>;
    const std::string name = "_EnsembleKalmanFilter_" + std::to_string(NX) + "_" + std::to_string(NZ) + "_8";
    nb::class_<T>(m, name.c_str())
        .def(nb::init<>())
        .def_prop_rw("members", [](const T& self) {
            std::vector<std::vector<double>> out;
            out.reserve(8);
            for (const auto& member : self.members) out.push_back(to_vector(member));
            return out;
        }, [](T& self, const std::vector<std::vector<double>>& value) {
            if (value.size() != 8) throw nb::value_error("members must contain exactly 8 vectors");
            for (std::size_t i = 0; i < 8; ++i) self.members[i] = to_vec<NX>(value[i], "member");
        })
        .def_prop_ro("x", [](const T& self) { return to_vector(self.x); })
        .def_prop_ro("P", [](const T& self) { return to_vector(self.P); })
        .def_prop_rw("R", [](const T& self) { return to_vector(self.R); },
                     [](T& self, const std::vector<double>& value) { self.R = to_mat<NZ, NZ>(value, "R"); })
        .def_prop_ro("last", [](const T& self) { return stats_to_handle(self.last); })
        .def("recompute_mean_covariance", &T::recompute_mean_covariance)
        .def("predict", [](T& self, nb::callable transition) {
            self.predict([&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); });
        }, "transition"_a)
        .def("correct_deterministic", [](T& self, nb::object z, nb::callable measurement, double eps) {
            auto stats = self.correct_deterministic(
                object_to_vec<NZ>(z, "z"),
                [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                eps);
            return stats_to_handle(stats);
        }, "z"_a, "measurement"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](T& self, nb::object measurements, nb::callable transition, nb::callable measurement,
                               bool return_stats, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                self.predict([&](const rk::Vec<NX>& x) { return object_to_vec<NX>(transition(numpy_view(x)), "transition result"); });
                return self.correct_deterministic(
                    z,
                    [&](const rk::Vec<NX>& x) { return object_to_vec<NZ>(measurement(numpy_view(x)), "measurement result"); },
                    eps);
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition"_a, "measurement"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps)
        .def("predict_batch", [](T& self, nb::callable transition_batch) {
            auto flat = object_to_flat_vector(transition_batch(numpy_view<8, NX>(self.members)), 8 * NX, "transition_batch result");
            for (std::size_t i = 0; i < 8; ++i) {
                for (std::size_t j = 0; j < NX; ++j) self.members[i][j] = flat[i * NX + j];
            }
            self.recompute_mean_covariance();
        }, "transition_batch"_a)
        .def("correct_deterministic_batch", [](T& self, nb::object z, nb::callable measurement_batch, double eps) {
            return stats_to_handle(enkf_correct_deterministic_batch(self, object_to_vec<NZ>(z, "z"), measurement_batch, eps));
        }, "z"_a, "measurement_batch"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many_batch", [](T& self, nb::object measurements, nb::callable transition_batch, nb::callable measurement_batch,
                                     bool return_stats, double eps) {
            auto out = run_many<NX, NZ>(measurements, return_stats, [&](const rk::Vec<NZ>& z) {
                auto flat = object_to_flat_vector(transition_batch(numpy_view<8, NX>(self.members)), 8 * NX, "transition_batch result");
                for (std::size_t i = 0; i < 8; ++i) {
                    for (std::size_t j = 0; j < NX; ++j) self.members[i][j] = flat[i * NX + j];
                }
                self.recompute_mean_covariance();
                return enkf_correct_deterministic_batch(self, z, measurement_batch, eps);
            });
            out["x"] = to_vector(self.x);
            out["P"] = to_vector(self.P);
            out["last"] = stats_to_handle(self.last);
            return out;
        }, "measurements"_a, "transition_batch"_a, "measurement_batch"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

double wrap_angle(double x) noexcept {
    constexpr double pi = 3.141592653589793238462643383279502884;
    while (x > pi) x -= 2.0 * pi;
    while (x < -pi) x += 2.0 * pi;
    return x;
}

class RangeBearingEKF2D {
public:
    rk::ExtendedKalmanFilter<4, 2> ekf{};
    double dt = 1.0;
    double landmark_x = 0.0;
    double landmark_y = 0.0;

    void predict() {
        ekf.predict(
            [&](const rk::Vec<4>& x) {
                return rk::Vec<4>{x[0] + dt * x[2], x[1] + dt * x[3], x[2], x[3]};
            },
            [&](const rk::Vec<4>&) {
                return rk::Mat<4, 4>{1.0, 0.0, dt, 0.0,
                                     0.0, 1.0, 0.0, dt,
                                     0.0, 0.0, 1.0, 0.0,
                                     0.0, 0.0, 0.0, 1.0};
            });
    }

    rk::Vec<2> measurement(const rk::Vec<4>& x) const {
        const double dx = x[0] - landmark_x;
        const double dy = x[1] - landmark_y;
        const double r = std::sqrt(dx * dx + dy * dy);
        return rk::Vec<2>{r, std::atan2(dy, dx)};
    }

    rk::Mat<2, 4> measurement_jacobian(const rk::Vec<4>& x) const {
        const double dx = x[0] - landmark_x;
        const double dy = x[1] - landmark_y;
        const double r2 = std::max(dx * dx + dy * dy, 1.0e-24);
        const double r = std::sqrt(r2);
        return rk::Mat<2, 4>{dx / r, dy / r, 0.0, 0.0,
                             -dy / r2, dx / r2, 0.0, 0.0};
    }

    rk::UpdateStats<4, 2> correct(const rk::Vec<2>& z, double eps = rk::kDefaultEps) {
        const rk::Vec<2> zhat = measurement(ekf.x);
        const rk::Mat<2, 4> H = measurement_jacobian(ekf.x);
        rk::Vec<2> innovation = z - zhat;
        innovation[1] = wrap_angle(innovation[1]);
        ekf.last = rk::linear_correct_with_innovation(ekf.x, ekf.P, innovation, H, ekf.R, eps);
        return ekf.last;
    }

    rk::UpdateStats<4, 2> update(const rk::Vec<2>& z, double eps = rk::kDefaultEps) {
        predict();
        return correct(z, eps);
    }
};

void bind_range_bearing_ekf2d(nb::module_& m) {
    nb::class_<RangeBearingEKF2D>(m, "RangeBearingEKF2D")
        .def(nb::init<>())
        .def_rw("dt", &RangeBearingEKF2D::dt)
        .def_rw("landmark_x", &RangeBearingEKF2D::landmark_x)
        .def_rw("landmark_y", &RangeBearingEKF2D::landmark_y)
        .def_prop_rw("x", [](const RangeBearingEKF2D& self) { return to_vector(self.ekf.x); },
                     [](RangeBearingEKF2D& self, nb::object value) { self.ekf.x = object_to_vec<4>(value, "x"); })
        .def_prop_rw("P", [](const RangeBearingEKF2D& self) { return to_vector(self.ekf.P); },
                     [](RangeBearingEKF2D& self, nb::object value) { self.ekf.P = object_to_mat<4, 4>(value, "P"); })
        .def_prop_rw("Q", [](const RangeBearingEKF2D& self) { return to_vector(self.ekf.Q); },
                     [](RangeBearingEKF2D& self, nb::object value) { self.ekf.Q = object_to_mat<4, 4>(value, "Q"); })
        .def_prop_rw("R", [](const RangeBearingEKF2D& self) { return to_vector(self.ekf.R); },
                     [](RangeBearingEKF2D& self, nb::object value) { self.ekf.R = object_to_mat<2, 2>(value, "R"); })
        .def_prop_ro("last", [](const RangeBearingEKF2D& self) { return stats_to_handle(self.ekf.last); })
        .def("predict", &RangeBearingEKF2D::predict)
        .def("measurement", [](const RangeBearingEKF2D& self, nb::object x) {
            return to_vector(self.measurement(object_to_vec<4>(x, "x")));
        }, "x"_a)
        .def("measurement_jacobian", [](const RangeBearingEKF2D& self, nb::object x) {
            return to_vector(self.measurement_jacobian(object_to_vec<4>(x, "x")));
        }, "x"_a)
        .def("correct", [](RangeBearingEKF2D& self, nb::object z, double eps) {
            return stats_to_handle(self.correct(object_to_vec<2>(z, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](RangeBearingEKF2D& self, nb::object z, double eps) {
            return stats_to_handle(self.update(object_to_vec<2>(z, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](RangeBearingEKF2D& self, nb::object measurements, bool return_stats, double eps) {
            auto out = run_many_no_gil<4, 2>(measurements, return_stats, [&](const rk::Vec<2>& z) {
                return self.update(z, eps);
            });
            out["x"] = to_vector(self.ekf.x);
            out["P"] = to_vector(self.ekf.P);
            out["last"] = stats_to_handle(self.ekf.last);
            return out;
        }, "measurements"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

// ---------------------------------------------------------------------------
// LinearKalmanFilterBank binding
// ---------------------------------------------------------------------------
// Bank exposes K filters with per-symbol x/P/R and a shared F/Q/H model. We
// transpose between the SoA internal layout (K-inner) and Python's natural AoS
// layout (K-leading) at the binding boundary so users see arrays shaped like
// (K, NX) and (K, NX, NX).

template <std::size_t NX, std::size_t NZ>
void bind_bank(nb::module_& m) {
    using T = rk::LinearKalmanFilterBank<NX, NZ>;
    const std::string name = "_LinearKalmanFilterBank_" + std::to_string(NX) + "_" + std::to_string(NZ);
    auto cls = nb::class_<T>(m, name.c_str())
        .def(nb::init<std::size_t>(), "K"_a)
        .def_prop_ro("K", [](const T& self) { return self.size(); })
        .def_prop_ro("nx", [](const T&) { return NX; })
        .def_prop_ro("nz", [](const T&) { return NZ; })

        // Per-symbol state. Returned as a flat std::vector of length K*NX in AoS
        // layout (filter k's component i at index k*NX + i). Python factory
        // wraps this as a (K, NX) numpy view.
        .def_prop_rw("x",
            [](const T& self) {
                const std::size_t K = self.size();
                std::vector<double> out(K * NX);
                for (std::size_t i = 0; i < NX; ++i) {
                    const double* col = self.x(i);
                    for (std::size_t k = 0; k < K; ++k) out[k * NX + i] = col[k];
                }
                return out;
            },
            [](T& self, const std::vector<double>& value) {
                const std::size_t K = self.size();
                if (value.size() != K * NX) {
                    throw nb::value_error(("x must have K*NX = " + std::to_string(K * NX) + " values").c_str());
                }
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t i = 0; i < NX; ++i)
                        self.x(i)[k] = value[k * NX + i];
            })

        // Per-symbol covariance, flat (K, NX, NX) row-major AoS.
        .def_prop_rw("P",
            [](const T& self) {
                const std::size_t K = self.size();
                std::vector<double> out(K * NX * NX);
                for (std::size_t i = 0; i < NX; ++i)
                    for (std::size_t j = 0; j < NX; ++j) {
                        const double* col = self.P(i, j);
                        for (std::size_t k = 0; k < K; ++k)
                            out[(k * NX + i) * NX + j] = col[k];
                    }
                return out;
            },
            [](T& self, const std::vector<double>& value) {
                const std::size_t K = self.size();
                if (value.size() != K * NX * NX) {
                    throw nb::value_error(("P must have K*NX*NX = " + std::to_string(K * NX * NX) + " values").c_str());
                }
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t i = 0; i < NX; ++i)
                        for (std::size_t j = 0; j < NX; ++j)
                            self.P(i, j)[k] = value[(k * NX + i) * NX + j];
            })

        // Per-symbol measurement noise, flat (K, NZ, NZ) row-major AoS.
        .def_prop_rw("R",
            [](const T& self) {
                const std::size_t K = self.size();
                std::vector<double> out(K * NZ * NZ);
                for (std::size_t i = 0; i < NZ; ++i)
                    for (std::size_t j = 0; j < NZ; ++j) {
                        const double* col = self.R(i, j);
                        for (std::size_t k = 0; k < K; ++k)
                            out[(k * NZ + i) * NZ + j] = col[k];
                    }
                return out;
            },
            [](T& self, const std::vector<double>& value) {
                const std::size_t K = self.size();
                if (value.size() != K * NZ * NZ) {
                    throw nb::value_error(("R must have K*NZ*NZ = " + std::to_string(K * NZ * NZ) + " values").c_str());
                }
                for (std::size_t k = 0; k < K; ++k)
                    for (std::size_t i = 0; i < NZ; ++i)
                        for (std::size_t j = 0; j < NZ; ++j)
                            self.R(i, j)[k] = value[(k * NZ + i) * NZ + j];
            })

        // Shared model
        .def_prop_rw("F", [](const T& self) { return to_vector(self.F); },
                     [](T& self, const std::vector<double>& value) { self.F = to_mat<NX, NX>(value, "F"); })
        .def_prop_rw("Q", [](const T& self) { return to_vector(self.Q); },
                     [](T& self, const std::vector<double>& value) { self.Q = to_mat<NX, NX>(value, "Q"); })
        .def_prop_rw("H", [](const T& self) { return to_vector(self.H); },
                     [](T& self, const std::vector<double>& value) { self.H = to_mat<NZ, NX>(value, "H"); })

        .def("predict", [](T& self, nb::object delta_t) {
            if (delta_t.ptr() != Py_None) {
                if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
                    self.predict_kinematic(nb::cast<double>(delta_t));
                } else {
                    throw nb::value_error("delta_t requires nx == 2*nz or nx == 3*nz");
                }
            } else {
                self.predict();
            }
        }, "delta_t"_a = nb::none())

        .def("update_many", [](T& self,
                               nb::object measurements,
                               nb::object delta_t,
                               nb::object measurement_variance,
                               bool record_states,
                               double eps) -> nb::dict {
            const std::size_t K = self.size();

            // measurements: (N, K, NZ) flat, length N * K * NZ
            auto flat_z = object_to_flat_vector(measurements, "measurements");
            if (flat_z.size() % (K * NZ) != 0) {
                throw nb::value_error(("measurements length must be a multiple of K*NZ = " +
                                       std::to_string(K * NZ)).c_str());
            }
            const std::size_t N = flat_z.size() / (K * NZ);
            if (N == 0) throw nb::value_error("update_many requires at least one tick");

            const bool have_dt = delta_t.ptr() != Py_None;
            std::vector<double> dts;
            if (have_dt) {
                if constexpr (!(NX == 2 * NZ || NX == 3 * NZ)) {
                    throw nb::value_error("delta_t requires nx == 2*nz or nx == 3*nz");
                }
                dts = object_to_flat_vector(delta_t, "delta_t");
                if (dts.size() != N) throw nb::value_error("delta_t must be shape (N,)");
                for (const double v : dts) {
                    if (!(v > 0.0) || !std::isfinite(v)) {
                        throw nb::value_error("delta_t values must be finite and positive");
                    }
                }
            }

            const bool have_mvar = measurement_variance.ptr() != Py_None;
            std::vector<double> mvars;
            std::size_t mvar_per_tick = 0;
            if (have_mvar) {
                mvars = object_to_flat_vector(measurement_variance, "measurement_variance");
                if constexpr (NZ == 1) {
                    // shape (N, K), one scalar variance per (tick, symbol)
                    mvar_per_tick = K;
                } else {
                    // shape (N, K, NZ, NZ)
                    mvar_per_tick = K * NZ * NZ;
                }
                if (mvars.size() != N * mvar_per_tick) {
                    throw nb::value_error(("measurement_variance must have " +
                                            std::to_string(N * mvar_per_tick) + " values").c_str());
                }
            }

            // Output buffer for state trajectories (K is middle dim, AoS-like)
            double* states_buf = nullptr;
            nb::object states_arr;
            if (record_states) {
                states_buf = new double[N * K * NX];
                nb::capsule del(states_buf, [](void* p) noexcept {
                    delete[] reinterpret_cast<double*>(p);
                });
                states_arr = nb::cast(
                    nb::ndarray<nb::numpy, double, nb::c_contig>(states_buf, {N, K, NX}, del));
            }

            {
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < N; ++i) {
                    // Apply per-tick R override
                    if (have_mvar) {
                        if constexpr (NZ == 1) {
                            // R(0, 0, k) = mvars[i * K + k]
                            const double* src = &mvars[i * K];
                            double* dst = self.R(0, 0);  // R_data
                            for (std::size_t k = 0; k < K; ++k) dst[k] = src[k];
                        } else {
                            // mvars[(i * K + k) * NZ * NZ + a * NZ + b]
                            const double* base = &mvars[i * mvar_per_tick];
                            for (std::size_t k = 0; k < K; ++k)
                                for (std::size_t a = 0; a < NZ; ++a)
                                    for (std::size_t b = 0; b < NZ; ++b)
                                        self.R(a, b)[k] = base[(k * NZ + a) * NZ + b];
                        }
                    }

                    // Predict
                    if constexpr (NX == 2 * NZ || NX == 3 * NZ) {
                        if (have_dt) self.predict_kinematic(dts[i]);
                        else self.predict();
                    } else {
                        self.predict();
                    }

                    // Correct
                    if constexpr (NZ == 1) {
                        // z layout: (N, K) → measurements[i * K + k]
                        self.correct_scalar(&flat_z[i * K], eps);
                    } else {
                        // z layout: (N, K, NZ). We need (NZ, K) view per tick — transpose.
                        // For NZ>1, build a local SoA z buffer.
                        std::vector<double> zk(NZ * K);
                        for (std::size_t k = 0; k < K; ++k)
                            for (std::size_t a = 0; a < NZ; ++a)
                                zk[a * K + k] = flat_z[(i * K + k) * NZ + a];
                        self.correct(zk.data(), eps);
                    }

                    if (record_states) {
                        for (std::size_t k = 0; k < K; ++k)
                            for (std::size_t a = 0; a < NX; ++a)
                                states_buf[(i * K + k) * NX + a] = self.x(a)[k];
                    }
                }
            }

            nb::dict out;
            out["count"] = N;
            out["K"] = K;
            if (record_states) out["states"] = states_arr;
            return out;
        }, "measurements"_a, "delta_t"_a = nb::none(), "measurement_variance"_a = nb::none(),
           "record_states"_a = false, "eps"_a = rk::kDefaultEps);
}

// Templated bindings are only instantiated at the nine Tier 1 + Tier 2 pairs.
// Pairs outside this list — and every dimension of the four callback-driven
// filter classes (Extended, Iterated Extended, Unscented, Ensemble) — are
// served by the runtime-sized DynXxx classes in kalman/dynamic.hpp.
//
// Tier 1: (1,1), (2,1), (3,1), (4,2), (4,4)   — canonical finance shapes.
// Tier 2: (6,2), (6,3), (8,4), (8,8)          — wider tape / factor models.
//
// Adding more pairs here is a single-line change but costs compile-time and
// peak memory linearly. Keep this list minimal; runtime fallback handles the
// rest at a small per-call overhead.
#define FOR_EACH_KEPT_PAIR(M) \
    M(1, 1) M(2, 1) M(3, 1) M(4, 2) M(4, 4) \
    M(6, 2) M(6, 3) M(8, 4) M(8, 8)

// BIND_ALL no longer instantiates EKF / IteratedEKF / UKF / EnKF: those filter
// classes call back into Python every iteration, so the templated specialization
// buys nothing measurable at runtime (Python overhead dominates), and the
// per-pair template instantiation cost is enormous. They live in the runtime
// classes below instead and accept any (nx, nz).
#define BIND_ALL(NX, NZ) \
    bind_update_stats<NX, NZ>(m); \
    bind_linear<NX, NZ>(m); \
    bind_adaptive<NX, NZ>(m);

// Same kept-pair set as everything else now.
#define BIND_BANK_PAIRS(M) FOR_EACH_KEPT_PAIR(M)

[[nodiscard]] inline bool is_kept_pair(std::size_t nx, std::size_t nz) noexcept {
    switch (nx) {
        case 1: return nz == 1;
        case 2: return nz == 1;
        case 3: return nz == 1;
        case 4: return nz == 2 || nz == 4;
        case 6: return nz == 2 || nz == 3;
        case 8: return nz == 4 || nz == 8;
        default: return false;
    }
}

template <template <std::size_t, std::size_t> class T>
nb::object construct_pair(std::size_t nx, std::size_t nz) {
    if (!is_kept_pair(nx, nz)) {
        throw nb::value_error(
            ("(nx, nz) = (" + std::to_string(nx) + ", " + std::to_string(nz) +
             ") is not in the templated kept-pair set; dispatch to the runtime "
             "(Dyn*) class instead").c_str());
    }
#define CASE(NX, NZ) if (nx == NX && nz == NZ) return nb::cast(T<NX, NZ>{});
    CASE(1, 1) CASE(2, 1) CASE(3, 1) CASE(4, 2) CASE(4, 4)
    CASE(6, 2) CASE(6, 3) CASE(8, 4) CASE(8, 8)
#undef CASE
    throw nb::value_error("unreachable");
}

nb::object construct_bank(std::size_t nx, std::size_t nz, std::size_t K) {
    if (!is_kept_pair(nx, nz)) {
        throw nb::value_error(
            ("(nx, nz) = (" + std::to_string(nx) + ", " + std::to_string(nz) +
             ") is not in the templated kept-pair set for LinearKalmanFilterBank; "
             "use the runtime _DynLinearKalmanFilterBank instead").c_str());
    }
    if (K == 0) throw nb::value_error("K must be positive");
#define CASE(NX, NZ) if (nx == NX && nz == NZ) return nb::cast(rk::LinearKalmanFilterBank<NX, NZ>(K));
    CASE(1, 1) CASE(2, 1) CASE(3, 1) CASE(4, 2) CASE(4, 4)
    CASE(6, 2) CASE(6, 3) CASE(8, 4) CASE(8, 8)
#undef CASE
    throw nb::value_error("unreachable");
}

// ---------------------------------------------------------------------------
// Runtime-sized (Dyn*) filter bindings
// ---------------------------------------------------------------------------
//
// All four callback-driven filters (Extended, Iterated Extended, Unscented,
// Ensemble) are exposed exclusively through their DynXxx runtime classes —
// the per-pair templated versions were dropped because their per-iteration
// Python callback dominates any C++ speedup the template gave.
//
// LinearKalmanFilter / AdaptiveKalmanFilter / LinearKalmanFilterBank also
// have DynXxx versions; they're the fallback for (nx, nz) pairs outside the
// nine kept by FOR_EACH_KEPT_PAIR. The C++ construct_linear / construct_bank
// dispatchers hide the choice from Python users — kalman.LinearKalmanFilter(5, 3)
// transparently returns a _DynLinearKalmanFilter.

// View helpers: hand the C++ data to Python as a non-owning numpy view so
// callbacks can read state without a copy. The view is consumed inside the
// callback's lifetime (we never keep it past the call) so no owner reference
// is needed.
inline auto dyn_numpy_view(const rk::DynVec& v) {
    return nb::ndarray<nb::numpy, const double, nb::c_contig>(v.data(), {v.size()});
}
inline auto dyn_numpy_view(const rk::DynMat& m) {
    return nb::ndarray<nb::numpy, const double, nb::c_contig>(m.data(), {m.rows(), m.cols()});
}
inline auto dyn_numpy_view_2d(const double* data, std::size_t r, std::size_t c) {
    return nb::ndarray<nb::numpy, const double, nb::c_contig>(data, {r, c});
}

inline rk::DynVec object_to_dyn_vec(nb::handle value, std::size_t expected, const char* name) {
    auto flat = object_to_flat_vector(value, expected, name);
    rk::DynVec out(expected);
    for (std::size_t i = 0; i < expected; ++i) out[i] = flat[i];
    return out;
}

inline rk::DynMat object_to_dyn_mat(nb::handle value, std::size_t r, std::size_t c, const char* name) {
    auto flat = object_to_flat_vector(value, r * c, name);
    rk::DynMat out(r, c);
    for (std::size_t i = 0; i < r; ++i)
        for (std::size_t j = 0; j < c; ++j) out(i, j) = flat[i * c + j];
    return out;
}

inline std::vector<double> dyn_vec_to_flat(const rk::DynVec& v) {
    return std::vector<double>(v.data(), v.data() + v.size());
}
inline std::vector<double> dyn_mat_to_flat(const rk::DynMat& m) {
    return std::vector<double>(m.data(), m.data() + m.size());
}

inline nb::dict dyn_stats_to_dict(const rk::DynUpdateStats& s) {
    nb::dict out;
    out["innovation"] = dyn_vec_to_flat(s.innovation);
    out["S"] = dyn_mat_to_flat(s.S);
    out["K"] = dyn_mat_to_flat(s.K);
    out["nis"] = s.nis;
    out["ok"] = s.ok;
    return out;
}

// Property pair generator: a flat std::vector<double> getter/setter for any
// (rows, cols)-shaped DynMat field. Used for x, P, F, Q, H, R bindings below.
template <typename T>
auto dyn_vec_prop_getter(rk::DynVec T::*field) {
    return [field](const T& self) { return dyn_vec_to_flat(self.*field); };
}
template <typename T>
auto dyn_vec_prop_setter(rk::DynVec T::*field, const char* name, std::size_t T::*size_field) {
    return [field, name, size_field](T& self, const std::vector<double>& value) {
        const std::size_t n = self.*size_field;
        if (value.size() != n) {
            throw nb::value_error((std::string(name) + " must have " + std::to_string(n) + " values").c_str());
        }
        for (std::size_t i = 0; i < n; ++i) (self.*field)[i] = value[i];
    };
}

template <typename T>
auto dyn_mat_prop_getter(rk::DynMat T::*field) {
    return [field](const T& self) { return dyn_mat_to_flat(self.*field); };
}
template <typename T>
auto dyn_mat_prop_setter(rk::DynMat T::*field, const char* name,
                          std::size_t T::*row_field, std::size_t T::*col_field) {
    return [field, name, row_field, col_field](T& self, const std::vector<double>& value) {
        const std::size_t r = self.*row_field;
        const std::size_t c = self.*col_field;
        if (value.size() != r * c) {
            throw nb::value_error((std::string(name) + " must have " + std::to_string(r * c) + " values").c_str());
        }
        for (std::size_t i = 0; i < r; ++i)
            for (std::size_t j = 0; j < c; ++j) (self.*field)(i, j) = value[i * c + j];
    };
}

// Bind all the Dyn* classes + factory dispatchers into the module. Single
// non-templated function so this compiles exactly once regardless of how
// many shapes the templated path supports.
void bind_dyn(nb::module_& m) {
    using rk::DynLinearKalmanFilter;
    using rk::DynAdaptiveKalmanFilter;
    using rk::DynLinearKalmanFilterBank;
    using rk::DynExtendedKalmanFilter;
    using rk::DynIteratedExtendedKalmanFilter;
    using rk::DynUnscentedKalmanFilter;
    using rk::DynEnsembleKalmanFilter;

    // --- DynLinearKalmanFilter ---
    nb::class_<DynLinearKalmanFilter>(m, "_DynLinearKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynLinearKalmanFilter& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynLinearKalmanFilter& self) { return self.nz; })
        .def_prop_rw("x", dyn_vec_prop_getter(&DynLinearKalmanFilter::x),
                     dyn_vec_prop_setter(&DynLinearKalmanFilter::x, "x", &DynLinearKalmanFilter::nx))
        .def_prop_rw("P", dyn_mat_prop_getter(&DynLinearKalmanFilter::P),
                     dyn_mat_prop_setter(&DynLinearKalmanFilter::P, "P", &DynLinearKalmanFilter::nx, &DynLinearKalmanFilter::nx))
        .def_prop_rw("F", dyn_mat_prop_getter(&DynLinearKalmanFilter::F),
                     dyn_mat_prop_setter(&DynLinearKalmanFilter::F, "F", &DynLinearKalmanFilter::nx, &DynLinearKalmanFilter::nx))
        .def_prop_rw("Q", dyn_mat_prop_getter(&DynLinearKalmanFilter::Q),
                     dyn_mat_prop_setter(&DynLinearKalmanFilter::Q, "Q", &DynLinearKalmanFilter::nx, &DynLinearKalmanFilter::nx))
        .def_prop_rw("H", dyn_mat_prop_getter(&DynLinearKalmanFilter::H),
                     dyn_mat_prop_setter(&DynLinearKalmanFilter::H, "H", &DynLinearKalmanFilter::nz, &DynLinearKalmanFilter::nx))
        .def_prop_rw("R", dyn_mat_prop_getter(&DynLinearKalmanFilter::R),
                     dyn_mat_prop_setter(&DynLinearKalmanFilter::R, "R", &DynLinearKalmanFilter::nz, &DynLinearKalmanFilter::nz))
        .def_prop_ro("last", [](const DynLinearKalmanFilter& self) { return dyn_stats_to_dict(self.last); })
        .def("predict", [](DynLinearKalmanFilter& self) { self.predict(); })
        .def("correct", [](DynLinearKalmanFilter& self, nb::object z, double eps) {
            return dyn_stats_to_dict(self.correct(object_to_dyn_vec(z, self.nz, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](DynLinearKalmanFilter& self, nb::object z, double eps) {
            return dyn_stats_to_dict(self.update(object_to_dyn_vec(z, self.nz, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](DynLinearKalmanFilter& self, nb::object measurements,
                                nb::object delta_t, nb::object measurement_variance,
                                bool record_states, bool return_stats, double eps) {
            // Runtime Dyn has no predict_kinematic and no per-tick R override.
            // Both raise ValueError so callers get the same exception type
            // they would from the templated bind_linear for non-kinematic dims.
            if (delta_t.ptr() != Py_None) {
                throw nb::value_error("delta_t requires nx == 2*nz or nx == 3*nz");
            }
            if (measurement_variance.ptr() != Py_None) {
                throw nb::value_error(
                    "measurement_variance is not yet supported on the runtime _DynLinearKalmanFilter");
            }
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (self.nz == 0 || flat.size() % self.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t count = flat.size() / self.nz;
            nb::dict out;
            nb::list all_stats;
            std::vector<double> states_flat;
            if (record_states) states_flat.resize(count * self.nx);
            bool ok = true;
            for (std::size_t i = 0; i < count; ++i) {
                rk::DynVec z(self.nz);
                for (std::size_t j = 0; j < self.nz; ++j) z[j] = flat[i * self.nz + j];
                auto stats = self.update(z, eps);
                ok = ok && stats.ok;
                if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
                if (record_states) {
                    for (std::size_t j = 0; j < self.nx; ++j)
                        states_flat[i * self.nx + j] = self.x[j];
                }
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.x);
            out["P"] = dyn_mat_to_flat(self.P);
            out["last"] = dyn_stats_to_dict(self.last);
            if (record_states) out["states"] = std::move(states_flat);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "delta_t"_a = nb::none(),
           "measurement_variance"_a = nb::none(),
           "record_states"_a = false, "return_stats"_a = false,
           "eps"_a = rk::kDefaultEps)
        .def("smooth", [](DynLinearKalmanFilter& self, nb::object measurements,
                          nb::object delta_t, nb::object measurement_variance,
                          bool record_covariances, double eps) -> nb::dict {
            // Runtime RTS smoother. Forward pass: predict + correct, recording
            // (x_filt, P_filt) and (x_pred, P_pred) for each tick. Backward pass:
            // for t = N-2..0, C = P_filt * F^T * inv(P_pred[t+1]);
            //                 x_smooth = x_filt + C*(x_smooth[t+1] - x_pred[t+1]);
            //                 P_smooth = P_filt + C*(P_smooth[t+1] - P_pred[t+1])*C^T.
            // delta_t / measurement_variance overrides are not yet supported on the
            // runtime path — both raise ValueError, matching the templated bind_linear
            // behavior for non-kinematic dims.
            if (delta_t.ptr() != Py_None) {
                throw nb::value_error("delta_t requires nx == 2*nz or nx == 3*nz");
            }
            if (measurement_variance.ptr() != Py_None) {
                throw nb::value_error(
                    "measurement_variance is not yet supported on the runtime _DynLinearKalmanFilter");
            }
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (self.nz == 0 || flat.size() % self.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t N = flat.size() / self.nz;
            if (N == 0) throw nb::value_error("smooth() requires at least one measurement");
            const std::size_t nx = self.nx;

            // Forward pass storage.
            std::vector<rk::DynVec> x_filt(N, rk::DynVec(nx));
            std::vector<rk::DynMat> P_filt(N, rk::DynMat(nx, nx));
            std::vector<rk::DynVec> x_pred(N, rk::DynVec(nx));
            std::vector<rk::DynMat> P_pred(N, rk::DynMat(nx, nx));
            bool ok = true;
            for (std::size_t t = 0; t < N; ++t) {
                self.predict();
                x_pred[t] = self.x;
                P_pred[t] = self.P;
                rk::DynVec z(self.nz);
                for (std::size_t j = 0; j < self.nz; ++j) z[j] = flat[t * self.nz + j];
                auto stats = self.correct(z, eps);
                ok = ok && stats.ok;
                x_filt[t] = self.x;
                P_filt[t] = self.P;
            }

            // Backward pass.
            std::vector<rk::DynVec> x_smooth = x_filt;
            std::vector<rk::DynMat> P_smooth = P_filt;
            rk::DynMat Ft = rk::transpose(self.F);
            for (std::size_t i = N - 1; i-- > 0; ) {
                rk::DynMat Pinv(nx, nx);
                if (!rk::inverse(P_pred[i + 1], Pinv, eps)) {
                    ok = false;
                    // Singular predicted covariance; leave smoothed = filtered for this step.
                    continue;
                }
                rk::DynMat C = P_filt[i] * Ft * Pinv;
                rk::DynVec dx = x_smooth[i + 1] - x_pred[i + 1];
                x_smooth[i] = x_filt[i] + C * dx;
                rk::DynMat dP = P_smooth[i + 1] - P_pred[i + 1];
                P_smooth[i] = P_filt[i] + C * dP * rk::transpose(C);
                rk::symmetrize(P_smooth[i]);
            }

            // Flat output buffers shaped (N, nx) and (N, nx, nx) row-major.
            auto vecs_to_flat = [&](const std::vector<rk::DynVec>& v) {
                std::vector<double> out(N * nx);
                for (std::size_t t = 0; t < N; ++t)
                    for (std::size_t i = 0; i < nx; ++i) out[t * nx + i] = v[t][i];
                return out;
            };
            auto mats_to_flat = [&](const std::vector<rk::DynMat>& v) {
                std::vector<double> out(N * nx * nx);
                for (std::size_t t = 0; t < N; ++t)
                    for (std::size_t i = 0; i < nx; ++i)
                        for (std::size_t j = 0; j < nx; ++j)
                            out[(t * nx + i) * nx + j] = v[t](i, j);
                return out;
            };
            nb::dict out;
            out["count"] = N;
            out["ok"] = ok;
            out["filtered_states"] = vecs_to_flat(x_filt);
            out["smoothed_states"] = vecs_to_flat(x_smooth);
            if (record_covariances) {
                out["filtered_covariances"] = mats_to_flat(P_filt);
                out["smoothed_covariances"] = mats_to_flat(P_smooth);
            }
            return out;
        }, "measurements"_a, "delta_t"_a = nb::none(),
           "measurement_variance"_a = nb::none(),
           "record_covariances"_a = false, "eps"_a = rk::kDefaultEps);

    // --- DynAdaptiveKalmanFilter ---
    // Properties delegate to .kf the same way the templated AdaptiveKalmanFilter
    // does — kept explicit here for clarity.
    nb::class_<DynAdaptiveKalmanFilter>(m, "_DynAdaptiveKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynAdaptiveKalmanFilter& self) { return self.kf.nx; })
        .def_prop_ro("nz", [](const DynAdaptiveKalmanFilter& self) { return self.kf.nz; })
        .def_prop_rw("x",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_vec_to_flat(self.kf.x); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nx) throw nb::value_error("x size mismatch");
                for (std::size_t i = 0; i < v.size(); ++i) self.kf.x[i] = v[i];
            })
        .def_prop_rw("P",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_mat_to_flat(self.kf.P); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nx * self.kf.nx) throw nb::value_error("P size mismatch");
                for (std::size_t i = 0; i < self.kf.nx; ++i)
                    for (std::size_t j = 0; j < self.kf.nx; ++j)
                        self.kf.P(i, j) = v[i * self.kf.nx + j];
            })
        .def_prop_rw("F",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_mat_to_flat(self.kf.F); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nx * self.kf.nx) throw nb::value_error("F size mismatch");
                for (std::size_t i = 0; i < self.kf.nx; ++i)
                    for (std::size_t j = 0; j < self.kf.nx; ++j)
                        self.kf.F(i, j) = v[i * self.kf.nx + j];
            })
        .def_prop_rw("Q",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_mat_to_flat(self.kf.Q); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nx * self.kf.nx) throw nb::value_error("Q size mismatch");
                for (std::size_t i = 0; i < self.kf.nx; ++i)
                    for (std::size_t j = 0; j < self.kf.nx; ++j)
                        self.kf.Q(i, j) = v[i * self.kf.nx + j];
            })
        .def_prop_rw("H",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_mat_to_flat(self.kf.H); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nz * self.kf.nx) throw nb::value_error("H size mismatch");
                for (std::size_t i = 0; i < self.kf.nz; ++i)
                    for (std::size_t j = 0; j < self.kf.nx; ++j)
                        self.kf.H(i, j) = v[i * self.kf.nx + j];
            })
        .def_prop_rw("R",
            [](const DynAdaptiveKalmanFilter& self) { return dyn_mat_to_flat(self.kf.R); },
            [](DynAdaptiveKalmanFilter& self, const std::vector<double>& v) {
                if (v.size() != self.kf.nz * self.kf.nz) throw nb::value_error("R size mismatch");
                for (std::size_t i = 0; i < self.kf.nz; ++i)
                    for (std::size_t j = 0; j < self.kf.nz; ++j)
                        self.kf.R(i, j) = v[i * self.kf.nz + j];
            })
        .def_prop_rw("forgetting", [](const DynAdaptiveKalmanFilter& self) { return self.options.forgetting; },
                     [](DynAdaptiveKalmanFilter& self, double v) { self.options.forgetting = v; })
        .def_prop_rw("min_variance", [](const DynAdaptiveKalmanFilter& self) { return self.options.min_variance; },
                     [](DynAdaptiveKalmanFilter& self, double v) { self.options.min_variance = v; })
        .def("predict", [](DynAdaptiveKalmanFilter& self) { self.predict(); })
        .def("correct", [](DynAdaptiveKalmanFilter& self, nb::object z, double eps) {
            return dyn_stats_to_dict(self.correct(object_to_dyn_vec(z, self.kf.nz, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](DynAdaptiveKalmanFilter& self, nb::object z, double eps) {
            return dyn_stats_to_dict(self.update(object_to_dyn_vec(z, self.kf.nz, "z"), eps));
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](DynAdaptiveKalmanFilter& self, nb::object measurements,
                                bool return_stats, double eps) {
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (flat.size() % self.kf.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t count = flat.size() / self.kf.nz;
            nb::dict out;
            nb::list all_stats;
            bool ok = true;
            for (std::size_t i = 0; i < count; ++i) {
                rk::DynVec z(self.kf.nz);
                for (std::size_t j = 0; j < self.kf.nz; ++j) z[j] = flat[i * self.kf.nz + j];
                auto stats = self.update(z, eps);
                ok = ok && stats.ok;
                if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.kf.x);
            out["P"] = dyn_mat_to_flat(self.kf.P);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "return_stats"_a = false, "eps"_a = rk::kDefaultEps);

    // --- DynLinearKalmanFilterBank ---
    // Same flat AoS layout as the templated _LinearKalmanFilterBank_NX_NZ for
    // API parity (x: K*NX, P: K*NX*NX, R: K*NZ*NZ — k-major). Internally the
    // class stores SoA (K-stride); the property getters/setters transpose.
    nb::class_<DynLinearKalmanFilterBank>(m, "_DynLinearKalmanFilterBank")
        .def(nb::init<std::size_t, std::size_t, std::size_t>(), "nx"_a, "nz"_a, "K"_a)
        .def_prop_ro("nx", [](const DynLinearKalmanFilterBank& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynLinearKalmanFilterBank& self) { return self.nz; })
        .def_prop_ro("K", [](const DynLinearKalmanFilterBank& self) { return self.K; })
        .def_prop_rw("x",
            [](const DynLinearKalmanFilterBank& self) {
                std::vector<double> out(self.K * self.nx);
                for (std::size_t i = 0; i < self.nx; ++i) {
                    const double* col = self.xptr(i);
                    for (std::size_t k = 0; k < self.K; ++k) out[k * self.nx + i] = col[k];
                }
                return out;
            },
            [](DynLinearKalmanFilterBank& self, const std::vector<double>& value) {
                if (value.size() != self.K * self.nx) {
                    throw nb::value_error(("x must have K*nx = " + std::to_string(self.K * self.nx) + " values").c_str());
                }
                for (std::size_t k = 0; k < self.K; ++k)
                    for (std::size_t i = 0; i < self.nx; ++i)
                        self.xptr(i)[k] = value[k * self.nx + i];
            })
        .def_prop_rw("P",
            [](const DynLinearKalmanFilterBank& self) {
                std::vector<double> out(self.K * self.nx * self.nx);
                for (std::size_t i = 0; i < self.nx; ++i)
                    for (std::size_t j = 0; j < self.nx; ++j) {
                        const double* col = self.Pptr(i, j);
                        for (std::size_t k = 0; k < self.K; ++k)
                            out[(k * self.nx + i) * self.nx + j] = col[k];
                    }
                return out;
            },
            [](DynLinearKalmanFilterBank& self, const std::vector<double>& value) {
                if (value.size() != self.K * self.nx * self.nx) {
                    throw nb::value_error(("P must have K*nx*nx = " +
                                           std::to_string(self.K * self.nx * self.nx) + " values").c_str());
                }
                for (std::size_t k = 0; k < self.K; ++k)
                    for (std::size_t i = 0; i < self.nx; ++i)
                        for (std::size_t j = 0; j < self.nx; ++j)
                            self.Pptr(i, j)[k] = value[(k * self.nx + i) * self.nx + j];
            })
        .def_prop_rw("R",
            [](const DynLinearKalmanFilterBank& self) {
                std::vector<double> out(self.K * self.nz * self.nz);
                for (std::size_t i = 0; i < self.nz; ++i)
                    for (std::size_t j = 0; j < self.nz; ++j) {
                        const double* col = self.Rptr(i, j);
                        for (std::size_t k = 0; k < self.K; ++k)
                            out[(k * self.nz + i) * self.nz + j] = col[k];
                    }
                return out;
            },
            [](DynLinearKalmanFilterBank& self, const std::vector<double>& value) {
                if (value.size() != self.K * self.nz * self.nz) {
                    throw nb::value_error(("R must have K*nz*nz = " +
                                           std::to_string(self.K * self.nz * self.nz) + " values").c_str());
                }
                for (std::size_t k = 0; k < self.K; ++k)
                    for (std::size_t i = 0; i < self.nz; ++i)
                        for (std::size_t j = 0; j < self.nz; ++j)
                            self.Rptr(i, j)[k] = value[(k * self.nz + i) * self.nz + j];
            })
        .def_prop_rw("F", dyn_mat_prop_getter(&DynLinearKalmanFilterBank::F),
                     dyn_mat_prop_setter(&DynLinearKalmanFilterBank::F, "F",
                                         &DynLinearKalmanFilterBank::nx, &DynLinearKalmanFilterBank::nx))
        .def_prop_rw("Q", dyn_mat_prop_getter(&DynLinearKalmanFilterBank::Q),
                     dyn_mat_prop_setter(&DynLinearKalmanFilterBank::Q, "Q",
                                         &DynLinearKalmanFilterBank::nx, &DynLinearKalmanFilterBank::nx))
        .def_prop_rw("H", dyn_mat_prop_getter(&DynLinearKalmanFilterBank::H),
                     dyn_mat_prop_setter(&DynLinearKalmanFilterBank::H, "H",
                                         &DynLinearKalmanFilterBank::nz, &DynLinearKalmanFilterBank::nx))
        .def("predict", [](DynLinearKalmanFilterBank& self, nb::object delta_t) {
            if (delta_t.ptr() != Py_None) {
                throw nb::value_error(
                    "delta_t is not yet supported on the runtime _DynLinearKalmanFilterBank");
            }
            self.predict();
        }, "delta_t"_a = nb::none())
        .def("correct", [](DynLinearKalmanFilterBank& self, nb::object z, double eps) {
            // z shape (K, nz) flat, length K*nz, k-major
            auto flat = object_to_flat_vector(z, "z");
            if (flat.size() != self.K * self.nz) {
                throw nb::value_error(("z must have K*nz = " +
                                       std::to_string(self.K * self.nz) + " values").c_str());
            }
            // Transpose AoS (K, nz) to the SoA layout the implementation expects
            // ([i*K + k], i.e. component-major + K-stride).
            std::vector<double> soa(self.K * self.nz);
            for (std::size_t k = 0; k < self.K; ++k)
                for (std::size_t i = 0; i < self.nz; ++i)
                    soa[i * self.K + k] = flat[k * self.nz + i];
            self.correct(soa.data(), eps);
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update", [](DynLinearKalmanFilterBank& self, nb::object z, double eps) {
            auto flat = object_to_flat_vector(z, "z");
            if (flat.size() != self.K * self.nz) {
                throw nb::value_error(("z must have K*nz = " +
                                       std::to_string(self.K * self.nz) + " values").c_str());
            }
            std::vector<double> soa(self.K * self.nz);
            for (std::size_t k = 0; k < self.K; ++k)
                for (std::size_t i = 0; i < self.nz; ++i)
                    soa[i * self.K + k] = flat[k * self.nz + i];
            self.update(soa.data(), eps);
        }, "z"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](DynLinearKalmanFilterBank& self,
                               nb::object measurements,
                               nb::object delta_t,
                               nb::object measurement_variance,
                               bool record_states,
                               double eps) -> nb::dict {
            // measurements: (N, K, nz) flat. We loop predict/correct in C++.
            // The runtime bank doesn't have a kinematic predict_kinematic
            // specialization and doesn't yet honor per-tick measurement
            // variance overrides — both raise ValueError so callers get the
            // same exception type the templated bank does when those features
            // are misused.
            if (delta_t.ptr() != Py_None) {
                throw nb::value_error(
                    "delta_t is not supported on the runtime _DynLinearKalmanFilterBank");
            }
            if (measurement_variance.ptr() != Py_None) {
                throw nb::value_error(
                    "measurement_variance is not yet supported on the runtime _DynLinearKalmanFilterBank");
            }
            auto flat = object_to_flat_vector(measurements, "measurements");
            const std::size_t step = self.K * self.nz;
            if (step == 0 || flat.size() % step != 0) {
                throw nb::value_error(("measurements length must be a multiple of K*nz = " +
                                       std::to_string(step)).c_str());
            }
            const std::size_t N = flat.size() / step;
            if (N == 0) throw nb::value_error("update_many requires at least one tick");

            // Allocate states buffer with new[] + capsule so we can hand a
            // c_contig (N, K, nx) ndarray to Python — matches the templated
            // bank's update_many return type.
            double* states_buf = nullptr;
            nb::object states_arr;
            if (record_states) {
                states_buf = new double[N * self.K * self.nx];
                nb::capsule del(states_buf, [](void* p) noexcept {
                    delete[] reinterpret_cast<double*>(p);
                });
                states_arr = nb::cast(
                    nb::ndarray<nb::numpy, double, nb::c_contig>(
                        states_buf, {N, self.K, self.nx}, del));
            }

            std::vector<double> soa(step);
            for (std::size_t t = 0; t < N; ++t) {
                self.predict();
                const double* row = flat.data() + t * step;
                for (std::size_t k = 0; k < self.K; ++k)
                    for (std::size_t i = 0; i < self.nz; ++i)
                        soa[i * self.K + k] = row[k * self.nz + i];
                self.correct(soa.data(), eps);
                if (record_states) {
                    double* dst = states_buf + t * self.K * self.nx;
                    for (std::size_t k = 0; k < self.K; ++k)
                        for (std::size_t i = 0; i < self.nx; ++i)
                            dst[k * self.nx + i] = self.xptr(i)[k];
                }
            }

            nb::dict out;
            std::vector<double> final_x(self.K * self.nx);
            for (std::size_t k = 0; k < self.K; ++k)
                for (std::size_t i = 0; i < self.nx; ++i)
                    final_x[k * self.nx + i] = self.xptr(i)[k];
            out["x"] = std::move(final_x);
            if (record_states) out["states"] = states_arr;
            return out;
        }, "measurements"_a, "delta_t"_a = nb::none(),
           "measurement_variance"_a = nb::none(),
           "record_states"_a = false, "eps"_a = rk::kDefaultEps);

    // --- DynExtendedKalmanFilter ---
    nb::class_<DynExtendedKalmanFilter>(m, "_DynExtendedKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynExtendedKalmanFilter& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynExtendedKalmanFilter& self) { return self.nz; })
        .def_prop_rw("x", dyn_vec_prop_getter(&DynExtendedKalmanFilter::x),
                     dyn_vec_prop_setter(&DynExtendedKalmanFilter::x, "x", &DynExtendedKalmanFilter::nx))
        .def_prop_rw("P", dyn_mat_prop_getter(&DynExtendedKalmanFilter::P),
                     dyn_mat_prop_setter(&DynExtendedKalmanFilter::P, "P",
                                         &DynExtendedKalmanFilter::nx, &DynExtendedKalmanFilter::nx))
        .def_prop_rw("Q", dyn_mat_prop_getter(&DynExtendedKalmanFilter::Q),
                     dyn_mat_prop_setter(&DynExtendedKalmanFilter::Q, "Q",
                                         &DynExtendedKalmanFilter::nx, &DynExtendedKalmanFilter::nx))
        .def_prop_rw("R", dyn_mat_prop_getter(&DynExtendedKalmanFilter::R),
                     dyn_mat_prop_setter(&DynExtendedKalmanFilter::R, "R",
                                         &DynExtendedKalmanFilter::nz, &DynExtendedKalmanFilter::nz))
        .def_prop_ro("last", [](const DynExtendedKalmanFilter& self) { return dyn_stats_to_dict(self.last); })
        .def("predict", [](DynExtendedKalmanFilter& self, nb::callable transition, nb::callable jacobian) {
            const std::size_t nx = self.nx;
            self.predict(
                [&](const rk::DynVec& x) {
                    return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result");
                },
                [&](const rk::DynVec& x) {
                    return object_to_dyn_mat(jacobian(dyn_numpy_view(x)), nx, nx, "transition jacobian result");
                });
        }, "transition"_a, "jacobian"_a)
        .def("correct", [](DynExtendedKalmanFilter& self, nb::object z,
                            nb::callable measurement, nb::callable jacobian, double eps) {
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            auto stats = self.correct(
                object_to_dyn_vec(z, nz, "z"),
                [&](const rk::DynVec& x) {
                    return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result");
                },
                [&](const rk::DynVec& x) {
                    return object_to_dyn_mat(jacobian(dyn_numpy_view(x)), nz, nx, "measurement jacobian result");
                },
                eps);
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement"_a, "jacobian"_a, "eps"_a = rk::kDefaultEps)
        .def("update_many", [](DynExtendedKalmanFilter& self, nb::object measurements,
                                nb::callable transition, nb::callable transition_jacobian,
                                nb::callable measurement, nb::callable measurement_jacobian,
                                bool return_stats, double eps) {
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (flat.size() % self.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t count = flat.size() / self.nz;
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            nb::dict out;
            nb::list all_stats;
            bool ok = true;
            auto transition_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result");
            };
            auto transition_jac_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_mat(transition_jacobian(dyn_numpy_view(x)), nx, nx, "transition jacobian result");
            };
            auto measurement_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result");
            };
            auto measurement_jac_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_mat(measurement_jacobian(dyn_numpy_view(x)), nz, nx, "measurement jacobian result");
            };
            for (std::size_t i = 0; i < count; ++i) {
                rk::DynVec z(nz);
                for (std::size_t j = 0; j < nz; ++j) z[j] = flat[i * nz + j];
                self.predict(transition_lambda, transition_jac_lambda);
                auto stats = self.correct(z, measurement_lambda, measurement_jac_lambda, eps);
                ok = ok && stats.ok;
                if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.x);
            out["P"] = dyn_mat_to_flat(self.P);
            out["last"] = dyn_stats_to_dict(self.last);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "transition"_a, "transition_jacobian"_a,
           "measurement"_a, "measurement_jacobian"_a,
           "return_stats"_a = false, "eps"_a = rk::kDefaultEps);

    // --- DynIteratedExtendedKalmanFilter ---
    nb::class_<DynIteratedExtendedKalmanFilter>(m, "_DynIteratedExtendedKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynIteratedExtendedKalmanFilter& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynIteratedExtendedKalmanFilter& self) { return self.nz; })
        .def_prop_rw("x", dyn_vec_prop_getter(&DynIteratedExtendedKalmanFilter::x),
                     dyn_vec_prop_setter(&DynIteratedExtendedKalmanFilter::x, "x", &DynIteratedExtendedKalmanFilter::nx))
        .def_prop_rw("P", dyn_mat_prop_getter(&DynIteratedExtendedKalmanFilter::P),
                     dyn_mat_prop_setter(&DynIteratedExtendedKalmanFilter::P, "P",
                                         &DynIteratedExtendedKalmanFilter::nx, &DynIteratedExtendedKalmanFilter::nx))
        .def_prop_rw("Q", dyn_mat_prop_getter(&DynIteratedExtendedKalmanFilter::Q),
                     dyn_mat_prop_setter(&DynIteratedExtendedKalmanFilter::Q, "Q",
                                         &DynIteratedExtendedKalmanFilter::nx, &DynIteratedExtendedKalmanFilter::nx))
        .def_prop_rw("R", dyn_mat_prop_getter(&DynIteratedExtendedKalmanFilter::R),
                     dyn_mat_prop_setter(&DynIteratedExtendedKalmanFilter::R, "R",
                                         &DynIteratedExtendedKalmanFilter::nz, &DynIteratedExtendedKalmanFilter::nz))
        .def_prop_ro("last", [](const DynIteratedExtendedKalmanFilter& self) { return dyn_stats_to_dict(self.last); })
        .def("predict", [](DynIteratedExtendedKalmanFilter& self, nb::callable transition, nb::callable jacobian) {
            const std::size_t nx = self.nx;
            self.predict(
                [&](const rk::DynVec& x) { return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result"); },
                [&](const rk::DynVec& x) { return object_to_dyn_mat(jacobian(dyn_numpy_view(x)), nx, nx, "transition jacobian result"); });
        }, "transition"_a, "jacobian"_a)
        .def("correct", [](DynIteratedExtendedKalmanFilter& self, nb::object z,
                            nb::callable measurement, nb::callable jacobian,
                            std::size_t max_iterations, double tolerance, double eps) {
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            auto stats = self.correct(
                object_to_dyn_vec(z, nz, "z"),
                [&](const rk::DynVec& x) { return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result"); },
                [&](const rk::DynVec& x) { return object_to_dyn_mat(jacobian(dyn_numpy_view(x)), nz, nx, "measurement jacobian result"); },
                max_iterations, tolerance, eps);
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement"_a, "jacobian"_a, "max_iterations"_a = 5, "tolerance"_a = 1.0e-10, "eps"_a = rk::kDefaultEps);

    // --- DynUnscentedKalmanFilter ---
    nb::class_<DynUnscentedKalmanFilter>(m, "_DynUnscentedKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynUnscentedKalmanFilter& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynUnscentedKalmanFilter& self) { return self.nz; })
        .def_prop_rw("x", dyn_vec_prop_getter(&DynUnscentedKalmanFilter::x),
                     dyn_vec_prop_setter(&DynUnscentedKalmanFilter::x, "x", &DynUnscentedKalmanFilter::nx))
        .def_prop_rw("P", dyn_mat_prop_getter(&DynUnscentedKalmanFilter::P),
                     dyn_mat_prop_setter(&DynUnscentedKalmanFilter::P, "P",
                                         &DynUnscentedKalmanFilter::nx, &DynUnscentedKalmanFilter::nx))
        .def_prop_rw("Q", dyn_mat_prop_getter(&DynUnscentedKalmanFilter::Q),
                     dyn_mat_prop_setter(&DynUnscentedKalmanFilter::Q, "Q",
                                         &DynUnscentedKalmanFilter::nx, &DynUnscentedKalmanFilter::nx))
        .def_prop_rw("R", dyn_mat_prop_getter(&DynUnscentedKalmanFilter::R),
                     dyn_mat_prop_setter(&DynUnscentedKalmanFilter::R, "R",
                                         &DynUnscentedKalmanFilter::nz, &DynUnscentedKalmanFilter::nz))
        .def_prop_rw("alpha", [](const DynUnscentedKalmanFilter& self) { return self.params.alpha; },
                     [](DynUnscentedKalmanFilter& self, double v) { self.params.alpha = v; })
        .def_prop_rw("beta", [](const DynUnscentedKalmanFilter& self) { return self.params.beta; },
                     [](DynUnscentedKalmanFilter& self, double v) { self.params.beta = v; })
        .def_prop_rw("kappa", [](const DynUnscentedKalmanFilter& self) { return self.params.kappa; },
                     [](DynUnscentedKalmanFilter& self, double v) { self.params.kappa = v; })
        .def_prop_ro("last", [](const DynUnscentedKalmanFilter& self) { return dyn_stats_to_dict(self.last); })
        .def("predict", [](DynUnscentedKalmanFilter& self, nb::callable transition, double jitter) {
            const std::size_t nx = self.nx;
            return self.predict(
                [&](const rk::DynVec& x) { return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result"); },
                jitter);
        }, "transition"_a, "jitter"_a = rk::kDefaultJitter)
        .def("correct", [](DynUnscentedKalmanFilter& self, nb::object z, nb::callable measurement,
                            double jitter, double eps) {
            const std::size_t nz = self.nz;
            auto stats = self.correct(
                object_to_dyn_vec(z, nz, "z"),
                [&](const rk::DynVec& x) { return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result"); },
                jitter, eps);
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement"_a, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        // predict_batch / correct_batch / update_many_batch take all sigma
        // points in one Python call. The Python user supplies a callable that
        // operates row-wise on a (2*nx+1, nx) array.
        .def("predict_batch", [](DynUnscentedKalmanFilter& self, nb::callable transition_batch, double jitter) {
            const std::size_t nx = self.nx;
            std::vector<rk::DynVec> sigma;
            if (!self.sigma_points(sigma, jitter)) return false;
            const std::size_t M = sigma.size();
            // Pack sigma into a (M, nx) contiguous buffer.
            std::vector<double> packed(M * nx);
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = sigma[i][j];
            auto packed_view = dyn_numpy_view_2d(packed.data(), M, nx);
            auto result_flat = object_to_flat_vector(transition_batch(packed_view), M * nx, "transition_batch result");

            std::vector<rk::DynVec> propagated(M, rk::DynVec(nx));
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) propagated[i][j] = result_flat[i * nx + j];

            rk::DynVec mean(nx);
            for (std::size_t i = 0; i < M; ++i) {
                const double w = self.wm(i);
                for (std::size_t j = 0; j < nx; ++j) mean[j] += propagated[i][j] * w;
            }
            rk::DynMat cov = self.Q;
            for (std::size_t i = 0; i < M; ++i) {
                rk::DynVec dx(nx);
                for (std::size_t j = 0; j < nx; ++j) dx[j] = propagated[i][j] - mean[j];
                const double w = self.wc(i);
                for (std::size_t r = 0; r < nx; ++r)
                    for (std::size_t c = 0; c < nx; ++c) cov(r, c) += w * dx[r] * dx[c];
            }
            self.x = mean;
            self.P = cov;
            rk::symmetrize(self.P);
            rk::floor_diagonal(self.P);
            return true;
        }, "transition_batch"_a, "jitter"_a = rk::kDefaultJitter)
        .def("correct_batch", [](DynUnscentedKalmanFilter& self, nb::object z,
                                  nb::callable measurement_batch, double jitter, double eps) {
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            rk::DynUpdateStats stats;
            std::vector<rk::DynVec> sigma;
            if (!self.sigma_points(sigma, jitter)) { stats.ok = false; return dyn_stats_to_dict(stats); }
            const std::size_t M = sigma.size();
            std::vector<double> packed(M * nx);
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = sigma[i][j];
            auto packed_view = dyn_numpy_view_2d(packed.data(), M, nx);
            auto result_flat = object_to_flat_vector(measurement_batch(packed_view), M * nz, "measurement_batch result");

            std::vector<rk::DynVec> zsigma(M, rk::DynVec(nz));
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nz; ++j) zsigma[i][j] = result_flat[i * nz + j];

            rk::DynVec zmean(nz);
            for (std::size_t i = 0; i < M; ++i) {
                const double w = self.wm(i);
                for (std::size_t j = 0; j < nz; ++j) zmean[j] += zsigma[i][j] * w;
            }
            rk::DynMat S = self.R;
            rk::DynMat Pxz(nx, nz);
            for (std::size_t i = 0; i < M; ++i) {
                rk::DynVec dx(nx), dz(nz);
                for (std::size_t j = 0; j < nx; ++j) dx[j] = sigma[i][j] - self.x[j];
                for (std::size_t j = 0; j < nz; ++j) dz[j] = zsigma[i][j] - zmean[j];
                const double w = self.wc(i);
                for (std::size_t r = 0; r < nz; ++r)
                    for (std::size_t c = 0; c < nz; ++c) S(r, c) += w * dz[r] * dz[c];
                for (std::size_t r = 0; r < nx; ++r)
                    for (std::size_t c = 0; c < nz; ++c) Pxz(r, c) += w * dx[r] * dz[c];
            }
            rk::symmetrize(S);
            rk::DynMat Sinv(nz, nz);
            if (!rk::inverse(S, Sinv, eps)) { stats.ok = false; return dyn_stats_to_dict(stats); }
            stats.K = Pxz * Sinv;
            rk::DynVec z_dyn = object_to_dyn_vec(z, nz, "z");
            stats.innovation = z_dyn - zmean;
            stats.S = S;
            rk::DynVec dx = stats.K * stats.innovation;
            for (std::size_t r = 0; r < nx; ++r) self.x[r] += dx[r];
            rk::DynMat KS = stats.K * S;
            rk::DynMat KSKt = KS * rk::transpose(stats.K);
            for (std::size_t i = 0; i < nx * nx; ++i) self.P.data()[i] -= KSKt.data()[i];
            rk::symmetrize(self.P);
            rk::floor_diagonal(self.P);
            stats.nis = rk::dot(stats.innovation, Sinv * stats.innovation);
            stats.ok = true;
            self.last = stats;
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement_batch"_a, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        .def("update_many_batch", [](DynUnscentedKalmanFilter& self, nb::object measurements,
                                      nb::callable transition_batch, nb::callable measurement_batch,
                                      bool return_stats, double jitter, double eps) {
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (flat.size() % self.nz != 0) throw nb::value_error("measurements length must be a multiple of nz");
            const std::size_t count = flat.size() / self.nz;
            nb::dict out;
            nb::list all_stats;
            bool ok = true;
            for (std::size_t i = 0; i < count; ++i) {
                rk::DynVec z(self.nz);
                for (std::size_t j = 0; j < self.nz; ++j) z[j] = flat[i * self.nz + j];
                // Use the same predict_batch / correct_batch logic as above. To avoid
                // duplicating the bodies we route through the binding functions
                // we just defined by leveraging this Python-callable approach:
                // here we just call the C++ side directly.
                // (Re-using the binding lambdas isn't feasible without extra plumbing,
                // so we re-implement compactly.)
                // -- predict_batch --
                {
                    const std::size_t nx = self.nx;
                    std::vector<rk::DynVec> sigma;
                    if (!self.sigma_points(sigma, jitter)) { ok = false; break; }
                    const std::size_t M = sigma.size();
                    std::vector<double> packed(M * nx);
                    for (std::size_t s = 0; s < M; ++s)
                        for (std::size_t j = 0; j < nx; ++j) packed[s * nx + j] = sigma[s][j];
                    auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
                    auto rflat = object_to_flat_vector(transition_batch(pv), M * nx, "transition_batch result");
                    std::vector<rk::DynVec> propagated(M, rk::DynVec(nx));
                    for (std::size_t s = 0; s < M; ++s)
                        for (std::size_t j = 0; j < nx; ++j) propagated[s][j] = rflat[s * nx + j];
                    rk::DynVec mean(nx);
                    for (std::size_t s = 0; s < M; ++s) {
                        const double w = self.wm(s);
                        for (std::size_t j = 0; j < nx; ++j) mean[j] += propagated[s][j] * w;
                    }
                    rk::DynMat cov = self.Q;
                    for (std::size_t s = 0; s < M; ++s) {
                        rk::DynVec dx(nx);
                        for (std::size_t j = 0; j < nx; ++j) dx[j] = propagated[s][j] - mean[j];
                        const double w = self.wc(s);
                        for (std::size_t r = 0; r < nx; ++r)
                            for (std::size_t c = 0; c < nx; ++c) cov(r, c) += w * dx[r] * dx[c];
                    }
                    self.x = mean;
                    self.P = cov;
                    rk::symmetrize(self.P);
                    rk::floor_diagonal(self.P);
                }
                // -- correct_batch --
                {
                    const std::size_t nx = self.nx;
                    const std::size_t nz = self.nz;
                    rk::DynUpdateStats stats;
                    std::vector<rk::DynVec> sigma;
                    if (!self.sigma_points(sigma, jitter)) { ok = false; break; }
                    const std::size_t M = sigma.size();
                    std::vector<double> packed(M * nx);
                    for (std::size_t s = 0; s < M; ++s)
                        for (std::size_t j = 0; j < nx; ++j) packed[s * nx + j] = sigma[s][j];
                    auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
                    auto rflat = object_to_flat_vector(measurement_batch(pv), M * nz, "measurement_batch result");
                    std::vector<rk::DynVec> zsigma(M, rk::DynVec(nz));
                    for (std::size_t s = 0; s < M; ++s)
                        for (std::size_t j = 0; j < nz; ++j) zsigma[s][j] = rflat[s * nz + j];
                    rk::DynVec zmean(nz);
                    for (std::size_t s = 0; s < M; ++s) {
                        const double w = self.wm(s);
                        for (std::size_t j = 0; j < nz; ++j) zmean[j] += zsigma[s][j] * w;
                    }
                    rk::DynMat S = self.R;
                    rk::DynMat Pxz(nx, nz);
                    for (std::size_t s = 0; s < M; ++s) {
                        rk::DynVec dx(nx), dz(nz);
                        for (std::size_t j = 0; j < nx; ++j) dx[j] = sigma[s][j] - self.x[j];
                        for (std::size_t j = 0; j < nz; ++j) dz[j] = zsigma[s][j] - zmean[j];
                        const double w = self.wc(s);
                        for (std::size_t r = 0; r < nz; ++r)
                            for (std::size_t c = 0; c < nz; ++c) S(r, c) += w * dz[r] * dz[c];
                        for (std::size_t r = 0; r < nx; ++r)
                            for (std::size_t c = 0; c < nz; ++c) Pxz(r, c) += w * dx[r] * dz[c];
                    }
                    rk::symmetrize(S);
                    rk::DynMat Sinv(nz, nz);
                    if (!rk::inverse(S, Sinv, eps)) { stats.ok = false; ok = false; }
                    else {
                        stats.K = Pxz * Sinv;
                        stats.innovation = z - zmean;
                        stats.S = S;
                        rk::DynVec dx = stats.K * stats.innovation;
                        for (std::size_t r = 0; r < nx; ++r) self.x[r] += dx[r];
                        rk::DynMat KS = stats.K * S;
                        rk::DynMat KSKt = KS * rk::transpose(stats.K);
                        for (std::size_t k = 0; k < nx * nx; ++k) self.P.data()[k] -= KSKt.data()[k];
                        rk::symmetrize(self.P);
                        rk::floor_diagonal(self.P);
                        stats.nis = rk::dot(stats.innovation, Sinv * stats.innovation);
                        stats.ok = true;
                        self.last = stats;
                    }
                    if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
                }
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.x);
            out["P"] = dyn_mat_to_flat(self.P);
            out["last"] = dyn_stats_to_dict(self.last);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "transition_batch"_a, "measurement_batch"_a,
           "return_stats"_a = false, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps)
        // Per-sample UKF update_many: invokes the Python `transition` and
        // `measurement` callbacks once per sigma point per tick. Slower than
        // update_many_batch but matches the templated UKF.update_many signature
        // used by UnscentedKalmanTuner and other helper code.
        .def("update_many", [](DynUnscentedKalmanFilter& self, nb::object measurements,
                                nb::callable transition, nb::callable measurement,
                                bool return_stats, double jitter, double eps) -> nb::dict {
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (self.nz == 0 || flat.size() % self.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t count = flat.size() / self.nz;
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            auto transition_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result");
            };
            auto measurement_lambda = [&](const rk::DynVec& x) {
                return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result");
            };
            nb::dict out;
            nb::list all_stats;
            bool ok = true;
            for (std::size_t i = 0; i < count; ++i) {
                rk::DynVec z(nz);
                for (std::size_t j = 0; j < nz; ++j) z[j] = flat[i * nz + j];
                const bool predicted = self.predict(transition_lambda, jitter);
                rk::DynUpdateStats stats;
                if (predicted) {
                    stats = self.correct(z, measurement_lambda, jitter, eps);
                } else {
                    stats.ok = false;
                }
                ok = ok && stats.ok;
                if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.x);
            out["P"] = dyn_mat_to_flat(self.P);
            out["last"] = dyn_stats_to_dict(self.last);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "transition"_a, "measurement"_a,
           "return_stats"_a = false, "jitter"_a = rk::kDefaultJitter, "eps"_a = rk::kDefaultEps);

    // --- DynEnsembleKalmanFilter ---
    nb::class_<DynEnsembleKalmanFilter>(m, "_DynEnsembleKalmanFilter")
        .def(nb::init<std::size_t, std::size_t>(), "nx"_a, "nz"_a)
        .def_prop_ro("nx", [](const DynEnsembleKalmanFilter& self) { return self.nx; })
        .def_prop_ro("nz", [](const DynEnsembleKalmanFilter& self) { return self.nz; })
        .def_prop_ro("x", [](const DynEnsembleKalmanFilter& self) { return dyn_vec_to_flat(self.x); })
        .def_prop_ro("P", [](const DynEnsembleKalmanFilter& self) { return dyn_mat_to_flat(self.P); })
        .def_prop_rw("R", dyn_mat_prop_getter(&DynEnsembleKalmanFilter::R),
                     dyn_mat_prop_setter(&DynEnsembleKalmanFilter::R, "R",
                                         &DynEnsembleKalmanFilter::nz, &DynEnsembleKalmanFilter::nz))
        .def_prop_ro("last", [](const DynEnsembleKalmanFilter& self) { return dyn_stats_to_dict(self.last); })
        .def_prop_rw("members",
            [](const DynEnsembleKalmanFilter& self) {
                std::vector<std::vector<double>> out;
                out.reserve(self.members.size());
                for (const auto& m_ : self.members) out.push_back(dyn_vec_to_flat(m_));
                return out;
            },
            [](DynEnsembleKalmanFilter& self, const std::vector<std::vector<double>>& v) {
                if (v.size() != self.members.size()) {
                    throw nb::value_error("members must have 8 vectors");
                }
                for (std::size_t i = 0; i < v.size(); ++i) {
                    if (v[i].size() != self.nx) throw nb::value_error("member size mismatch");
                    for (std::size_t j = 0; j < self.nx; ++j) self.members[i][j] = v[i][j];
                }
            })
        .def("recompute_mean_covariance", &DynEnsembleKalmanFilter::recompute_mean_covariance)
        .def("predict", [](DynEnsembleKalmanFilter& self, nb::callable transition) {
            const std::size_t nx = self.nx;
            self.predict([&](const rk::DynVec& x) {
                return object_to_dyn_vec(transition(dyn_numpy_view(x)), nx, "transition result");
            });
        }, "transition"_a)
        .def("correct_deterministic", [](DynEnsembleKalmanFilter& self, nb::object z,
                                          nb::callable measurement, double eps) {
            const std::size_t nz = self.nz;
            auto stats = self.correct_deterministic(
                object_to_dyn_vec(z, nz, "z"),
                [&](const rk::DynVec& x) { return object_to_dyn_vec(measurement(dyn_numpy_view(x)), nz, "measurement result"); },
                eps);
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement"_a, "eps"_a = rk::kDefaultEps)
        .def("predict_batch", [](DynEnsembleKalmanFilter& self, nb::callable transition_batch) {
            const std::size_t nx = self.nx;
            const std::size_t M = self.members.size();
            std::vector<double> packed(M * nx);
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = self.members[i][j];
            auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
            auto rflat = object_to_flat_vector(transition_batch(pv), M * nx, "transition_batch result");
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) self.members[i][j] = rflat[i * nx + j];
            self.recompute_mean_covariance();
        }, "transition_batch"_a)
        .def("correct_deterministic_batch", [](DynEnsembleKalmanFilter& self, nb::object z,
                                                nb::callable measurement_batch, double eps) {
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            const std::size_t M = self.members.size();
            std::vector<double> packed(M * nx);
            for (std::size_t i = 0; i < M; ++i)
                for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = self.members[i][j];
            auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
            auto rflat = object_to_flat_vector(measurement_batch(pv), M * nz, "measurement_batch result");
            std::vector<rk::DynVec> y_members(M, rk::DynVec(nz));
            rk::DynVec y_mean(nz);
            const double inv_n = 1.0 / static_cast<double>(M);
            const double inv_nm1 = 1.0 / static_cast<double>(M - 1);
            for (std::size_t i = 0; i < M; ++i) {
                for (std::size_t j = 0; j < nz; ++j) y_members[i][j] = rflat[i * nz + j];
                for (std::size_t j = 0; j < nz; ++j) y_mean[j] += y_members[i][j] * inv_n;
            }
            rk::DynMat Pxy(nx, nz);
            rk::DynMat Pyy = self.R;
            for (std::size_t i = 0; i < M; ++i) {
                rk::DynVec dx(nx), dy(nz);
                for (std::size_t j = 0; j < nx; ++j) dx[j] = self.members[i][j] - self.x[j];
                for (std::size_t j = 0; j < nz; ++j) dy[j] = y_members[i][j] - y_mean[j];
                for (std::size_t r = 0; r < nx; ++r)
                    for (std::size_t c = 0; c < nz; ++c) Pxy(r, c) += inv_nm1 * dx[r] * dy[c];
                for (std::size_t r = 0; r < nz; ++r)
                    for (std::size_t c = 0; c < nz; ++c) Pyy(r, c) += inv_nm1 * dy[r] * dy[c];
            }
            rk::symmetrize(Pyy);
            rk::DynMat PyyInv(nz, nz);
            rk::DynUpdateStats stats;
            if (!rk::inverse(Pyy, PyyInv, eps)) { stats.ok = false; return dyn_stats_to_dict(stats); }
            stats.K = Pxy * PyyInv;
            rk::DynVec z_dyn = object_to_dyn_vec(z, nz, "z");
            stats.innovation = z_dyn - y_mean;
            stats.S = Pyy;
            for (std::size_t i = 0; i < M; ++i) {
                rk::DynVec yi(nz);
                for (std::size_t j = 0; j < nz; ++j) yi[j] = z_dyn[j] - y_members[i][j];
                rk::DynVec dxi = stats.K * yi;
                for (std::size_t j = 0; j < nx; ++j) self.members[i][j] += dxi[j];
            }
            self.recompute_mean_covariance();
            stats.nis = rk::dot(stats.innovation, PyyInv * stats.innovation);
            stats.ok = true;
            self.last = stats;
            return dyn_stats_to_dict(stats);
        }, "z"_a, "measurement_batch"_a, "eps"_a = rk::kDefaultEps)
        // Batched update_many: one Python callback invocation per tick handles
        // all 8 ensemble members at once. Mirrors the templated bind_enkf8
        // .update_many_batch signature so the Python tuner / wrapper code can
        // call either backend identically.
        .def("update_many_batch", [](DynEnsembleKalmanFilter& self, nb::object measurements,
                                      nb::callable transition_batch, nb::callable measurement_batch,
                                      bool return_stats, double eps) -> nb::dict {
            auto flat = object_to_flat_vector(measurements, "measurements");
            if (self.nz == 0 || flat.size() % self.nz != 0) {
                throw nb::value_error("measurements length must be a multiple of nz");
            }
            const std::size_t count = flat.size() / self.nz;
            const std::size_t nx = self.nx;
            const std::size_t nz = self.nz;
            const std::size_t M = self.members.size();
            const double inv_n = 1.0 / static_cast<double>(M);
            const double inv_nm1 = 1.0 / static_cast<double>(M - 1);
            nb::dict out;
            nb::list all_stats;
            bool ok = true;
            std::vector<double> packed(M * nx);
            for (std::size_t t = 0; t < count; ++t) {
                // -- predict_batch --
                for (std::size_t i = 0; i < M; ++i)
                    for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = self.members[i][j];
                {
                    auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
                    auto rflat = object_to_flat_vector(transition_batch(pv), M * nx,
                                                        "transition_batch result");
                    for (std::size_t i = 0; i < M; ++i)
                        for (std::size_t j = 0; j < nx; ++j) self.members[i][j] = rflat[i * nx + j];
                    self.recompute_mean_covariance();
                }

                // -- correct_deterministic_batch --
                for (std::size_t i = 0; i < M; ++i)
                    for (std::size_t j = 0; j < nx; ++j) packed[i * nx + j] = self.members[i][j];
                rk::DynUpdateStats stats;
                {
                    auto pv = dyn_numpy_view_2d(packed.data(), M, nx);
                    auto rflat = object_to_flat_vector(measurement_batch(pv), M * nz,
                                                        "measurement_batch result");
                    std::vector<rk::DynVec> y_members(M, rk::DynVec(nz));
                    rk::DynVec y_mean(nz);
                    for (std::size_t i = 0; i < M; ++i) {
                        for (std::size_t j = 0; j < nz; ++j) y_members[i][j] = rflat[i * nz + j];
                        for (std::size_t j = 0; j < nz; ++j) y_mean[j] += y_members[i][j] * inv_n;
                    }
                    rk::DynMat Pxy(nx, nz);
                    rk::DynMat Pyy = self.R;
                    for (std::size_t i = 0; i < M; ++i) {
                        rk::DynVec dx(nx), dy(nz);
                        for (std::size_t j = 0; j < nx; ++j) dx[j] = self.members[i][j] - self.x[j];
                        for (std::size_t j = 0; j < nz; ++j) dy[j] = y_members[i][j] - y_mean[j];
                        for (std::size_t r = 0; r < nx; ++r)
                            for (std::size_t c = 0; c < nz; ++c) Pxy(r, c) += inv_nm1 * dx[r] * dy[c];
                        for (std::size_t r = 0; r < nz; ++r)
                            for (std::size_t c = 0; c < nz; ++c) Pyy(r, c) += inv_nm1 * dy[r] * dy[c];
                    }
                    rk::symmetrize(Pyy);
                    rk::DynMat PyyInv(nz, nz);
                    if (!rk::inverse(Pyy, PyyInv, eps)) {
                        stats.ok = false;
                    } else {
                        stats.K = Pxy * PyyInv;
                        rk::DynVec z_dyn(nz);
                        for (std::size_t j = 0; j < nz; ++j) z_dyn[j] = flat[t * nz + j];
                        stats.innovation = z_dyn - y_mean;
                        stats.S = Pyy;
                        for (std::size_t i = 0; i < M; ++i) {
                            rk::DynVec yi(nz);
                            for (std::size_t j = 0; j < nz; ++j) yi[j] = z_dyn[j] - y_members[i][j];
                            rk::DynVec dxi = stats.K * yi;
                            for (std::size_t j = 0; j < nx; ++j) self.members[i][j] += dxi[j];
                        }
                        self.recompute_mean_covariance();
                        stats.nis = rk::dot(stats.innovation, PyyInv * stats.innovation);
                        stats.ok = true;
                        self.last = stats;
                    }
                }
                ok = ok && stats.ok;
                if (return_stats) all_stats.append(dyn_stats_to_dict(stats));
            }
            out["count"] = count;
            out["ok"] = ok;
            out["x"] = dyn_vec_to_flat(self.x);
            out["P"] = dyn_mat_to_flat(self.P);
            out["last"] = dyn_stats_to_dict(self.last);
            if (return_stats) out["stats"] = all_stats;
            return out;
        }, "measurements"_a, "transition_batch"_a, "measurement_batch"_a,
           "return_stats"_a = false, "eps"_a = rk::kDefaultEps);
}

// LinearKalmanFilter / AdaptiveKalmanFilter / LinearKalmanFilterBank factories
// that transparently pick templated (for the nine kept pairs) or Dyn* (for any
// other dimension). The Python user just calls kalman.LinearKalmanFilter(nx, nz)
// and gets the right thing.

nb::object construct_linear_dispatch(std::size_t nx, std::size_t nz) {
    if (is_kept_pair(nx, nz)) return construct_pair<rk::LinearKalmanFilter>(nx, nz);
    return nb::cast(rk::DynLinearKalmanFilter(nx, nz));
}
nb::object construct_adaptive_dispatch(std::size_t nx, std::size_t nz) {
    if (is_kept_pair(nx, nz)) return construct_pair<rk::AdaptiveKalmanFilter>(nx, nz);
    return nb::cast(rk::DynAdaptiveKalmanFilter(nx, nz));
}
nb::object construct_bank_dispatch(std::size_t nx, std::size_t nz, std::size_t K) {
    if (K == 0) throw nb::value_error("K must be positive");
    if (is_kept_pair(nx, nz)) return construct_bank(nx, nz, K);
    return nb::cast(rk::DynLinearKalmanFilterBank(nx, nz, K));
}

} // namespace

// Module name is set by CMake via -DKALMAN_MODULE_NAME=_core_<backend>
// so the same translation unit can build into _core_generic, _core_x86_v3,
// _core_x86_v4, etc. Defaults to _core for stand-alone compilation.
#ifndef KALMAN_MODULE_NAME
#define KALMAN_MODULE_NAME _core
#endif
NB_MODULE(KALMAN_MODULE_NAME, m) {
    m.doc() = "Fixed-size C++23 Kalman filters";
    m.attr("MAX_DIMENSION") = kMaxPythonDimension;
    m.def("version", &rk::version);
    m.def("supported_dimensions", [] { return std::vector<std::size_t>{1, 2, 3, 4, 5, 6, 7, 8}; });
    m.def("_linear_recommendation", [](nb::object data_points, std::size_t nx, std::size_t nz,
                                       double dt, const std::string& model, double minimum_variance,
                                       nb::object delta_t) {
        auto [flat_samples, delta_t_values, sample_count] = object_to_samples_and_delta_t(data_points, delta_t, nz);
        return linear_recommendation_to_dict(rk::linear_recommendation(
            flat_samples, sample_count, nx, nz, dt, model, minimum_variance, delta_t_values));
    }, "data_points"_a, "nx"_a, "nz"_a, "dt"_a = 1.0, "model"_a = "auto", "minimum_variance"_a = 1.0e-12,
       "delta_t"_a = nb::none());

    // Templated fixed-size classes for the 9 kept (NX, NZ) pairs (Tier 1 + Tier 2).
    // Each instantiates ~5-10 nb::class_<> per pair; keeping the list short controls
    // compile-time memory. See FOR_EACH_KEPT_PAIR above for the exact pairs.
    FOR_EACH_KEPT_PAIR(BIND_ALL)
    bind_range_bearing_ekf2d(m);

#define BIND_BANK(NX, NZ) bind_bank<NX, NZ>(m);
    BIND_BANK_PAIRS(BIND_BANK)
#undef BIND_BANK

    // Runtime-sized fallback classes (Dyn*). One nb::class_<> per filter kind, not
    // per (NX, NZ). These accept any nx, nz at construction and use std::vector<>
    // storage with runtime loop bounds. Used for every (NX, NZ) that isn't kept
    // by FOR_EACH_KEPT_PAIR — gives up some autovectorization in exchange for
    // bounded template surface. EKF/IteratedEKF/UKF/EnKF are *always* Dyn:
    // they take Python callbacks, which dominate any per-iteration template win.
    bind_dyn(m);

    // Factory dispatchers. Linear / Adaptive / Bank pick the templated class if
    // (nx, nz) is one of the 9 kept pairs, otherwise return a Dyn instance — the
    // user-facing API never raises "unsupported dimension". EKF / IEKF / UKF / EnKF
    // always return Dyn.
    m.def("LinearKalmanFilter", &construct_linear_dispatch, "nx"_a, "nz"_a);
    m.def("AdaptiveKalmanFilter", &construct_adaptive_dispatch, "nx"_a, "nz"_a);
    m.def("LinearKalmanFilterBank", &construct_bank_dispatch, "nx"_a, "nz"_a, "K"_a);
    m.def("ExtendedKalmanFilter",
          [](std::size_t nx, std::size_t nz) { return rk::DynExtendedKalmanFilter(nx, nz); },
          "nx"_a, "nz"_a);
    m.def("IteratedExtendedKalmanFilter",
          [](std::size_t nx, std::size_t nz) { return rk::DynIteratedExtendedKalmanFilter(nx, nz); },
          "nx"_a, "nz"_a);
    m.def("UnscentedKalmanFilter",
          [](std::size_t nx, std::size_t nz) { return rk::DynUnscentedKalmanFilter(nx, nz); },
          "nx"_a, "nz"_a);
    m.def("EnsembleKalmanFilter",
          [](std::size_t nx, std::size_t nz, std::size_t ensemble_size) {
              if (ensemble_size != 8) {
                  throw nb::value_error("EnsembleKalmanFilter currently supports ensemble_size=8 only");
              }
              return rk::DynEnsembleKalmanFilter(nx, nz);
          },
          "nx"_a, "nz"_a, "ensemble_size"_a = 8);

    m.def("make_scalar_random_walk", [](
        double initial_value,
        double initial_variance,
        double process_variance,
        double measurement_variance) {
        return rk::make_scalar_random_walk(initial_value, initial_variance, process_variance, measurement_variance);
    }, "initial_value"_a, "initial_variance"_a, "process_variance"_a, "measurement_variance"_a);

    m.def("make_constant_velocity_1d", [](
        double initial_position,
        double initial_velocity,
        double dt,
        double position_variance,
        double velocity_variance,
        double process_position_variance,
        double process_velocity_variance,
        double measurement_variance) {
        return rk::make_constant_velocity_1d(
            initial_position, initial_velocity, dt, position_variance, velocity_variance,
            process_position_variance, process_velocity_variance, measurement_variance);
    }, "initial_position"_a, "initial_velocity"_a, "dt"_a, "position_variance"_a, "velocity_variance"_a,
       "process_position_variance"_a, "process_velocity_variance"_a, "measurement_variance"_a);

    m.def("make_constant_acceleration_1d", [](
        double initial_position,
        double initial_velocity,
        double initial_acceleration,
        double dt,
        double position_variance,
        double velocity_variance,
        double acceleration_variance,
        double process_position_variance,
        double process_velocity_variance,
        double process_acceleration_variance,
        double measurement_variance) {
        return rk::make_constant_acceleration_1d(
            initial_position, initial_velocity, initial_acceleration, dt,
            position_variance, velocity_variance, acceleration_variance,
            process_position_variance, process_velocity_variance,
            process_acceleration_variance, measurement_variance);
    }, "initial_position"_a, "initial_velocity"_a, "initial_acceleration"_a, "dt"_a,
       "position_variance"_a, "velocity_variance"_a, "acceleration_variance"_a,
       "process_position_variance"_a, "process_velocity_variance"_a,
       "process_acceleration_variance"_a, "measurement_variance"_a);
}
