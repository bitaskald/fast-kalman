cmake_minimum_required(VERSION 3.20)

project(
  kalman
  VERSION 0.3.0
  DESCRIPTION "Very fast Kalman filters."
  LANGUAGES CXX
)

include(GNUInstallDirs)

option(KALMAN_BUILD_PYTHON "Build the nanobind Python extension" OFF)
option(KALMAN_BUILD_TESTS "Build smoke tests" OFF)

# Target CPU microarchitecture, passed verbatim as -march=<value>.
#
# Empty (default): no -march= flag — uses the compiler's portable baseline (x86-64 ABI,
#   i.e. SSE2-era for amd64). Safe for the build host and any compatible target.
# Common explicit choices (build host ISA must support whatever you pick, since these
# enable instructions the resulting binary will require at runtime on the deploy host):
#
#   x86-64-v2         — SSE3 / SSSE3 / SSE4.1 / SSE4.2 / POPCNT (~2008+ CPUs)
#   x86-64-v3         — AVX / AVX2 / FMA / BMI1 / BMI2         (Haswell+, 2013+)
#   x86-64-v4         — AVX-512 F/BW/CD/DQ/VL                  (Skylake-X / Ice Lake+)
#
# You can also pass specific GCC/Clang -march names (haswell, skylake-avx512, znver3,
# znver4, neoverse-v1, ...). Do NOT use "native" — the resulting binary won't run on
# any CPU older than the build host's, which makes it useless for distribution.
set(KALMAN_TARGET_ARCH "" CACHE STRING
    "Target CPU microarchitecture passed to -march= (e.g. x86-64-v3, x86-64-v4). Empty = portable baseline.")
set_property(CACHE KALMAN_TARGET_ARCH PROPERTY STRINGS
    "" "x86-64-v2" "x86-64-v3" "x86-64-v4"
    "haswell" "skylake" "skylake-avx512" "icelake-server" "sapphirerapids"
    "znver2" "znver3" "znver4")

# Default to Release if the caller didn't pick a build type. Single-config generators
# silently default to no optimization otherwise, which masks the library's speedups.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Default build type" FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

add_library(kalman src/kalman.cpp)
add_library(kalman::kalman ALIAS kalman)

target_compile_features(kalman PUBLIC cxx_std_23)
target_include_directories(
  kalman
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# Tiny fixed-size matmuls live or die on autovectorization. Force -O3 in Release on
# GCC/Clang (CMake's default Release is -O3 there already, but distro-patched toolchains
# sometimes downgrade to -O2). KALMAN_TARGET_ARCH adds -march= when set.
if(NOT MSVC)
  target_compile_options(
    kalman
    PRIVATE
      $<$<CONFIG:Release>:-O3>
  )
  if(KALMAN_TARGET_ARCH)
    target_compile_options(
      kalman
      PRIVATE
        $<$<CONFIG:Release>:-march=${KALMAN_TARGET_ARCH}>
    )
  endif()
endif()

set_target_properties(
  kalman
  PROPERTIES
    EXPORT_NAME kalman
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)

if(KALMAN_BUILD_TESTS)
  enable_testing()
  add_executable(kalman_smoke_test tests/cpp/kalman_smoke_test.cpp)
  target_link_libraries(kalman_smoke_test PRIVATE kalman::kalman)
  add_test(NAME kalman_smoke_test COMMAND kalman_smoke_test)
endif()

if(KALMAN_BUILD_PYTHON)
  message(STATUS "fast-kalman is compiling its C++/nanobind extension from source. This can take a few minutes.")
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(nanobind CONFIG REQUIRED)

  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" KALMAN_SYSTEM_PROCESSOR)

  # Build one Python module per ISA backend. Each module compiles the same
  # bindings.cpp + kalman.cpp from scratch with its own -march= flag, so the
  # heavily-templated hot kernels in include/kalman/{kalman,bank}.hpp get
  # autovectorized for that target. Runtime dispatch happens in
  # python/kalman/__init__.py via goblin_cpu_features.
  #
  # _core_generic:     portable baseline (no -march; runs anywhere the platform
  #   ABI supports). Always built; used as a fallback when no SIMD-specialized
  #   variant matches the host CPU.
  # _core_x86_avx:     AVX 256-bit FP (Sandy/Ivy Bridge, 2011-2013). Built only
  #   on x86_64 hosts.
  # _core_x86_avx2:    AVX2 + FMA + BMI1/BMI2 (Haswell+, 2013). Built only on
  #   x86_64 hosts. Same -march as x86-64-v3.
  # _core_x86_avx512:  AVX-512 F/BW/CD/DQ/VL (Skylake-X / Ice Lake+, 2017).
  #   Built only on x86_64 hosts. Same -march as x86-64-v4.
  #
  # We don't write any manual SIMD intrinsics — gcc 16 sees -march= and
  # autovectorizes the tiny matmuls in include/kalman/*.hpp accordingly. The
  # backend names reflect the ISA the compiler is targeting, not anything we
  # do by hand.
  #
  # Adding new backends (e.g. ARM SVE2) means a new entry here + a new
  # _BACKENDS row in python/kalman/__init__.py.

  # STABLE_ABI: nanobind emits Py_LIMITED_API bindings so one wheel runs across
  # all CPython versions >= the configured limited-API floor. Combined with
  # requires-python = ">=3.12" in pyproject.toml this yields cp312-abi3-<plat>
  # wheels that ship 3.12, 3.13, 3.14, ... in a single file per platform.
  function(kalman_add_backend name extra_compile_options)
    nanobind_add_module(${name} STABLE_ABI src/python/bindings.cpp src/kalman.cpp)
    target_include_directories(${name} PRIVATE
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
    target_compile_features(${name} PRIVATE cxx_std_23)
    # Tell bindings.cpp which module name to emit. CMake passes
    # -DKALMAN_MODULE_NAME=${name}, e.g. -DKALMAN_MODULE_NAME=_core_x86_avx512,
    # which the preprocessor substitutes into NB_MODULE(...).
    target_compile_definitions(${name} PRIVATE KALMAN_MODULE_NAME=${name})
    if(NOT MSVC)
      target_compile_options(${name} PRIVATE
        $<$<CONFIG:Release>:-O3>)
      foreach(opt IN LISTS extra_compile_options)
        target_compile_options(${name} PRIVATE
          $<$<CONFIG:Release>:${opt}>)
      endforeach()
    endif()
    install(TARGETS ${name} LIBRARY DESTINATION kalman)
  endfunction()

  # Portable baseline — always built. Runs anywhere the platform ABI supports.
  kalman_add_backend(_core_generic "")

  # x86_64: AVX (Sandy Bridge) / AVX2+FMA (Haswell) / AVX-512 (Skylake-X) tiers.
  # The CPU dispatcher in python/kalman/__init__.py picks the highest tier the
  # host supports at import time.
  if(KALMAN_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
    kalman_add_backend(_core_x86_avx "-march=sandybridge")
    kalman_add_backend(_core_x86_avx2 "-march=x86-64-v3")
    kalman_add_backend(_core_x86_avx512 "-march=x86-64-v4")

  # Linux aarch64 (Graviton, Ampere, …): NEON baseline + SVE.
  elseif(KALMAN_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND NOT APPLE)
    kalman_add_backend(_core_linux_aarch64_asimd "-march=armv8-a+simd")
    kalman_add_backend(_core_linux_aarch64_sve "-march=armv8.2-a+sve")

  # Apple Silicon (M1/M2/M3/M4): NEON. SVE/SME on M-series isn't widely usable
  # from generic codegen yet; revisit when toolchains are stable.
  elseif(APPLE AND KALMAN_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
    kalman_add_backend(_core_macos_arm64_neon "-mcpu=apple-m1")

  # LoongArch64 (Loongson): LSX (128-bit) and LASX (256-bit) SIMD.
  # The new-world toolchain (loongarch64-loongson-linux-gnu-gcc) ships its
  # own libstdc++/libgcc which the system loader doesn't know about, so we
  # static-link those runtime libraries for both worlds. Same pattern as
  # negcycle uses for LoongArch backends.
  elseif(KALMAN_SYSTEM_PROCESSOR MATCHES "loongarch64")
    kalman_add_backend(_core_linux_loongarch64_lsx "-mlsx")
    kalman_add_backend(_core_linux_loongarch64_lasx "-mlsx;-mlasx")
    foreach(t IN ITEMS _core_generic _core_linux_loongarch64_lsx _core_linux_loongarch64_lasx)
      target_link_options(${t} PRIVATE -static-libstdc++ -static-libgcc)
    endforeach()

  # PowerPC64 little-endian (POWER8+): VSX 128-bit SIMD.
  elseif(KALMAN_SYSTEM_PROCESSOR MATCHES "ppc64|powerpc64")
    kalman_add_backend(_core_linux_powerpc64_vsx "-mcpu=power8;-mvsx")
  endif()
endif()

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(
  TARGETS kalman
  EXPORT kalmanTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(
  EXPORT kalmanTargets
  NAMESPACE kalman::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kalman
)

include(CMakePackageConfigHelpers)
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/kalmanConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

configure_package_config_file(
  cmake/kalmanConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/kalmanConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kalman
)

install(
  FILES
    "${CMAKE_CURRENT_BINARY_DIR}/kalmanConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/kalmanConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kalman
)
