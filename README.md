# keelcpp/fft

Lightweight, high-performance C++20 Fast Fourier Transform library built on [`keelcpp/keel`](https://github.com/keelcpp/keel) under the `0BSD` license.

## Features

- **Arbitrary Transform Lengths (`N >= 1`):**
  - Direct register/stack codelets for small `N` (`1, 2, 3, 4, 5, 8, 16`).
  - Self-sorting SIMD **Stockham mixed-radix `{2, 3, 4, 5, 8}`** SoA pipeline with pre-packed per-stage twiddles, fused AoS↔SoA entry/exit, and L1D cache-set skew padding for all powers of two (`2^k`) and `{2, 3, 5}`-smooth lengths (`480, 960, 1000, 1536, ...`).
  - Vectorized **Bluestein** chirp-z convolution with exact `u64` modular phase reduction for prime and rough composite lengths (`f64` and `f32`).
- **Universal Half-Size RFFT / IRFFT:** Packed `N/2` complex sub-plan + symmetric half-work SIMD twist/untwist for **all even `N >= 2`** (not just powers of two), plus odd-`N` support, `fft_1d_real`, and `ifft_1d_symmetric`.
- **Real-Time Audio Ready & Bounded Caching:** Unified `FftPlan1DT<T>` (`FftPlan1D` / `FftPlan1DF32`) with `scratch_bytes()` and explicit `keel::Arena& scratch` overloads for guaranteed zero-allocation, zero-TLS execution in real-time audio callbacks, plus bounded `keel::LruCache` thread-local caching for stateless helpers.
- **1-D, 2-D, Strided N-D Batches & Spectrum Shifts:** Explicit-order `fft_2d`, `ifft_2d`, `rfft_2d`, `irfft_2d`, `FftBatchLayout` (`from_col_major` / `from_row_major`), and aliasing-safe `fftshift_1d` / `ifftshift_1d` / `fftshift_2d` / `ifftshift_2d`.
- **SIMD + Portable Fallback:** Google Highway (`KEEL_FFT_WITH_HIGHWAY=ON` by default: AVX2, AVX-512, NEON, WASM SIMD128) and zero-dependency portable C++20 fallback (`KEEL_FFT_WITH_HIGHWAY=OFF`), zero STL in `include/keel/fft.h`, and `-fno-exceptions -fno-rtti` support.

## CMake Integration

Links as `keel::fft` (`find_package(keel_fft)` or `FetchContent`).

## Build, Test & Benchmark

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKEEL_FFT_BUILD_BENCHMARKS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
python tests/verify_reference.py build/Release/test_fft.exe
./build/bench_fft
```
