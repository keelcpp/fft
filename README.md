# keelcpp/fft

Lightweight, high-performance C++20 Fast Fourier Transform library built on [`keelcpp/keel`](https://github.com/keelcpp/keel) (`>= 1.5.3`) under the `0BSD` license — full `f32`, `f64`, `c32`, `c64` support, Google Highway SIMD acceleration + physical-core SPMD multi-threading, deterministic zero-allocation real-time `Arena&` execution, zero STL or C stdlib headers in public API, and `-fno-exceptions -fno-rtti` compatibility.

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **Arbitrary Transform Lengths (`N >= 1`):**
  - Direct register/L1 leaf SIMD codelets for small `N` (`1, 2, 3, 4, 5, 7, 8, 16, 32, 64`), fused `8x8` Stage 0+1 macro-passes for `f32` (`N <= 4096`), and stack-resident SoA execution for `N <= 512`.
  - Self-sorting SIMD **Stockham mixed-radix `{2, 3, 4, 5, 7, 8}`** SoA pipeline (`ceil(c2 / 3)` minimal pass count, native SIMD Stage-0 Radix-8/5/7 in-register transposes, pre-packed per-stage twiddles, and L1D cache-set skew padding) for all `{2, 3, 5, 7}`-smooth lengths (`480, 960, 1000, 1536, 1792, 28672, ...`).
  - **Two-Phase Cache-Blocked Six-Step** decomposition (`N = N1 * N2` for `N >= 24576`) with 256-bit SIMD panel transposes, fused twiddle stores, and dual L2-direct (`1T`) / Six-Step (`MT`) dispatch.
  - Vectorized & multi-threaded **Bluestein** chirp-z convolution with exact `u64` modular phase reduction for prime and rough composite lengths (`f64` and `f32`).
- **Physical-Core Multi-Threading & Real-Time Audio Safety:**
  - Automatic work-proportional parallelization across `keel::parallel_team` (`KEEL_FFT_WITH_THREADS=ON` by default) for large 1-D C2C/RFFT/IRFFT/Bluestein transforms, batches, and 2-D matrices, controlled via `keel::fft::set_num_threads(u32)` and `keel::fft::get_num_threads()`.
  - Explicit `keel::Arena& scratch` overloads on `FftPlan1DT<T>` (`FftPlan1D` / `FftPlan1DF32`) and 2-D transforms guarantee deterministic single-threaded, zero-allocation, zero-TLS execution in real-time audio callbacks (`scratch_bytes()`), while stateless helpers use a bounded `keel::LruCache` thread-local plan cache.
- **Universal Half-Size RFFT / IRFFT:** Packed `N/2` complex sub-plan + compact `64x`-compressed `anchor + fine` symmetric half-work SIMD twist/untwist (in-place zero-`z_aos` Six-Step path at large `N`) for **all even `N >= 2`**, plus odd-`N` support, `fft_1d_real`, and `ifft_1d_symmetric`.
- **L2-Panel-Tiled 2-D, Strided N-D Batches & Spectrum Shifts:** Single-team L2-panel-tiled `fft_2d`, `rfft_2d`, `irfft_2d` (zero global matrix transpose buffer), strided `FftBatchLayout` (`from_col_major` / `from_row_major` with automatic L2 slab transposes along strided leading axes), and aliasing-safe `fftshift_1d` / `ifftshift_1d` / `fftshift_2d` / `ifftshift_2d`.
- **SIMD + Portable Fallback:** Google Highway (`KEEL_FFT_WITH_HIGHWAY=ON` by default: AVX2, AVX-512, NEON, SVE, WASM SIMD128) and zero-dependency portable C++20 fallback (`KEEL_FFT_WITH_HIGHWAY=OFF`).

## CMake Integration

Links as `keel::fft` (`find_package(keel_fft)` or `FetchContent`).

## Benchmarks

Head-to-head single-threaded and multi-threaded benchmarks against **PocketFFT** (`scipy.fft` / `numpy.fft`) and **FFTW 3.3.10** (`SSE2 + AVX + AVX2 + Combined Threads`):

- **Latest reports:** [Windows x64 (`windows-x64.md`)](benchmarks/results/windows-x64.md) | [All results (`benchmarks/results/`)](benchmarks/results/)

Reproduce locally (automatically fetches & caches PocketFFT and FFTW 3.3.10 in `build-bench/`, builds in `Release`, and writes `benchmarks/results/<os>-<arch>.md`):

```powershell
# Windows (cmd / PowerShell)
scripts\windows\run_benchmarks.cmd
```

```bash
# Linux
./scripts/linux/run_benchmarks.sh
```

## Build & Test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
python3 tests/verify_reference.py build/test_fft
```
