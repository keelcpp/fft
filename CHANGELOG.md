# Changelog

All notable changes to `keelcpp/fft` are documented in this file.

## [1.1.0] - 2026-12-02

### Added
- **Thread-pool configuration API & `keel` `1.4.0` integration (`include/keel/fft.h`, `src/fft.cpp`, `CMakeLists.txt`, `cmake/keel_fftConfig.cmake.in`)**:
  - Added `KEEL_FFT_WITH_THREADS` CMake option (`ON` by default), `KEEL_FFT_HAS_THREAD_API`, `keel::fft::set_num_threads(u32)`, and `keel::fft::get_num_threads()` backed by `keel::sys_physical_cpu_count()`, `keel::parallel_team()`, `keel::TeamBarrier`, and `keel::in_parallel_region()` from `keel` `1.4.0`.
  - Preserved strict deterministic single-threaded, zero-allocation real-time execution on all explicit `Arena& scratch` overloads.
- **Native Radix-7 Stockham butterflies & small codelet (`src/fft_internal.h`, `src/fft_stockham_highway.cpp`, `src/fft_portable_impl.h`)**:
  - Extended smooth Stockham factorization from `{2, 3, 5}` to `{2, 3, 5, 7}` with scalar and Highway SIMD `bfly7` kernels plus a direct `N == 7` codelet, eliminating Bluestein fallback on `7`-smooth lengths (`1792`, `3584`, `28672`, `57344`, ...).
- **Dynamic FFTW3 head-to-head benchmark suite (`benchmarks/bench_vs_fftw.cpp`, `CMakeLists.txt`)**:
  - Added `bench_vs_fftw` loading `libfftw3` / `libfftw3f` and `libfftw3_threads` / `libfftw3f_threads` at runtime via `keel::DynLib` (zero GPL linkage) to benchmark 1-D C2C, 1-D RFFT, strided/batched transforms, 2-D C2C/RFFT, and plan creation against `FFTW_ESTIMATE` and `FFTW_MEASURE`.

### Performance
- **Two-Phase Cache-Blocked Six-Step 1-D FFT, RFFT/IRFFT & Bluestein (`src/fft.cpp`, `src/fft_twist_highway.cpp`, `src/fft_portable.cpp`)**:
  - Implemented balanced `{2, 3, 5, 7}` Six-Step decomposition (`N = N1 * N2` for `N >= 24576`) executing in 2 global memory passes with 1 `TeamBarrier`, 256-bit SIMD cache-blocked panel transposes (`transpose_complex`), compact block-anchored + fine twiddle tables (`six_step_twiddle_mul_store`), and adaptive per-thread panel widths.
  - Added dual direct L2-resident Stockham (`1T` / `Arena&`) + Six-Step (`MT`) dispatch for `N <= 32768` (`f64`) and `N <= 65536` (`f32`).
  - Eliminated intermediate `z_aos` (`half * sizeof(Complex<T>)`) scratch allocations in Six-Step `exec_rfft` and non-aliasing `exec_irfft` via in-place `rfft_untwist_aos_range` / direct output `irfft_twist_aos_range`, keeping `N = 4194304` `f64` RFFT/IRFFT within a single `64 MB` `Arena` reservation (`3.7x–5.1x` faster on `12` cores).
  - Parallelized large Bluestein convolutions (`conv_m >= 24576`) within a single `parallel_team` launch.
- **Single-threaded Stockham, leaf codelets & compact plan-builder acceleration (`src/fft_stockham_highway.cpp`, `src/fft_twist_highway.cpp`, `src/fft_internal.h`, `src/fft.cpp`)**:
  - Added compile-time octant-symmetric 64th-root twiddle tables (`CodeletTwiddles<T>`) and dedicated SIMD leaf codelets for `N = 16, 32, 64` (including 100% in-register YMM execution) plus fused L1 `8x8` Stage 0+1 macro-passes for `f32` (`N <= 4096`).
  - Switched power-of-two stage decomposition to minimal pass count `ceil(c2 / 3)` (`{8, 4, 2}`) and added 256-bit in-register Stage-0 (`l == 1`) transposes (`transpose4x8_store_f64`, `transpose8x8_store_f32`), enabling native SIMD `radix == 8`, `5`, and `7` at Stage 0.
  - Replaced full-length `rfft_w` tables (`N / 4 + 1` entries) with branchless `64x`-compact `anchor + fine` RFFT untwist / IRFFT twist tables (`16.8 MB -> 263 KB` at `N = 4M`) and block-anchored parallel `f64` linear twiddle generation (`FftPlan1D::create(1048576)` `115x` faster: `30.43 ms -> 0.27 ms`).
- **Single-team L2-panel-tiled 2-D & strided N-D batch transforms (`src/fft.cpp`)**:
  - Fused `fft_2d`, `rfft_2d`, and `irfft_2d` into single-team execution with L2-resident column panel transposes, removing the full-matrix intermediate transpose buffer in `fft_2d` and accelerating strided column-axis `exec_batch` up to `28x–34x`.

## [1.0.0] - 2026-11-15

### Added
- Initial stable release of `keel::fft`: `FftPlan1DT<T>` (`FftPlan1D`, `FftPlan1DF32`), Stockham mixed-radix `{2, 3, 4, 5, 8}` Highway SIMD & portable kernels, exact-phase Bluestein chirp-z convolution, universal half-size `rfft`/`irfft`, 1-D/2-D/batched APIs, `fftshift`/`ifftshift`, real-time `Arena&` overloads, bounded thread-local `LruCache`, and SciPy/MATLAB differential verification.
