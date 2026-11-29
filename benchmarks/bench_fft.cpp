#include "keel/fft.h"

#ifndef POCKETFFT_CACHE_SIZE
#define POCKETFFT_CACHE_SIZE 32
#endif
#ifndef POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_NO_MULTITHREADING
#endif
#include "pocketfft_hdronly.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace keel;
using namespace keel::fft;

namespace {

using Clock = std::chrono::steady_clock;

volatile double g_sink = 0.0;

template <typename Fn>
double bench_ns_per_op(Fn&& fn, double target_batch_ms = 12.0, int trials = 7) {
    // Warmup + calibrate inner loop count
    fn();
    fn();

    int iters = 1;
    for (;;) {
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (ms >= 2.0 || iters >= (1 << 20)) {
            if (ms > 0.0) {
                const double scaled = static_cast<double>(iters) * (target_batch_ms / ms);
                iters = std::max(1, std::min(1 << 22, static_cast<int>(scaled)));
            }
            break;
        }
        iters *= 4;
    }

    double samples[15];
    const int n_trials = std::min(trials, 15);
    for (int t = 0; t < n_trials; ++t) {
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            fn();
        }
        const auto t1 = Clock::now();
        const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples[t] = ns / static_cast<double>(iters);
    }
    std::sort(samples, samples + n_trials);
    // Use 25th-percentile / second-best to reject OS scheduling spikes while avoiding timer-granularity flukes
    return samples[n_trials >= 5 ? 1 : 0];
}

double c2c_gflops(usize n, double ns) {
    if (n <= 1 || ns <= 0.0) return 0.0;
    const double ops = 5.0 * static_cast<double>(n) * std::log2(static_cast<double>(n));
    return ops / ns;
}

double rfft_gflops(usize n, double ns) {
    if (n <= 1 || ns <= 0.0) return 0.0;
    const double ops = 2.5 * static_cast<double>(n) * std::log2(static_cast<double>(n));
    return ops / ns;
}

void fill_c64(Array<c64>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const double x = static_cast<double>(i) * 0.137;
        buf[i] = c64(std::cos(x), std::sin(x * 1.7));
    }
}

void fill_c32(Array<c32>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const float x = static_cast<float>(i) * 0.137f;
        buf[i] = c32(std::cos(x), std::sin(x * 1.7f));
    }
}

void fill_f64(Array<f64>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        buf[i] = std::cos(static_cast<double>(i) * 0.213) + 0.5 * std::sin(static_cast<double>(i) * 0.071);
    }
}

void fill_f32(Array<f32>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        buf[i] = std::cos(static_cast<float>(i) * 0.213f) + 0.5f * std::sin(static_cast<float>(i) * 0.071f);
    }
}

void run_c2c_f64_suite() {
    const usize sizes[] = {16, 64, 256, 512, 1024, 2048, 4096, 16384, 65536, 480, 960, 1000, 1536, 127, 1009};
    std::printf("\n=== 1D C2C Forward f64 (FftPlan1D vs PocketFFT) ===\n");
    std::printf("%8s | %10s | %10s | %9s | %9s | %8s\n",
                "N", "keel (ns)", "pfft (ns)", "keel GF/s", "pfft GF/s", "keel/pfft");
    std::printf("---------+------------+------------+-----------+-----------+----------\n");

    for (usize n : sizes) {
        Array<c64> in(n, c64(0.0, 0.0));
        Array<c64> out(n, c64(0.0, 0.0));
        fill_c64(in);

        auto plan_res = FftPlan1D::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1D& plan = *plan_res;

#ifdef KEEL_FFT_HAS_ARENA_EXEC
        Arena rt_scratch(16ULL * 1024 * 1024);
        plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward, rt_scratch);
        const double keel_ns = bench_ns_per_op([&]() {
            plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward, rt_scratch);
            g_sink += out[0].real();
        });
#else
        plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward);
        const double keel_ns = bench_ns_per_op([&]() {
            plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward);
            g_sink += out[0].real();
        });
#endif

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t stride{static_cast<ptrdiff_t>(sizeof(std::complex<double>))};
        const pocketfft::shape_t axes{0};
        const auto* p_in = reinterpret_cast<const std::complex<double>*>(in.data());
        auto* p_out = reinterpret_cast<std::complex<double>*>(out.data());

        pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0, 1);
        const double pfft_ns = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0, 1);
            g_sink += p_out[0].real();
        });

        // Sanity check numerical parity between keel::fft and PocketFFT
        Array<c64> k_chk(n, c64(0.0, 0.0));
        plan.exec(in.as_ref(), k_chk.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward);
        double max_err = 0.0;
        for (usize i = 0; i < n; ++i) {
            const double dr = k_chk[i].re - p_out[i].real();
            const double di = k_chk[i].im - p_out[i].imag();
            max_err = std::max(max_err, std::hypot(dr, di));
        }
        KEEL_ASSERT(max_err < 1e-9);

        std::printf("%8zu | %10.1f | %10.1f | %9.2f | %9.2f | %7.2fx\n",
                    static_cast<size_t>(n), keel_ns, pfft_ns,
                    c2c_gflops(n, keel_ns), c2c_gflops(n, pfft_ns), keel_ns / pfft_ns);
    }
}

void run_c2c_f32_suite() {
    const usize sizes[] = {16, 64, 256, 512, 1024, 2048, 4096, 16384, 65536, 480, 960, 1000, 1536, 127, 1009};
    std::printf("\n=== 1D C2C Forward f32 (FftPlan1DF32 vs PocketFFT) ===\n");
    std::printf("%8s | %10s | %10s | %9s | %9s | %8s\n",
                "N", "keel (ns)", "pfft (ns)", "keel GF/s", "pfft GF/s", "keel/pfft");
    std::printf("---------+------------+------------+-----------+-----------+----------\n");

    for (usize n : sizes) {
        Array<c32> in(n, c32(0.0f, 0.0f));
        Array<c32> out(n, c32(0.0f, 0.0f));
        fill_c32(in);

        auto plan_res = FftPlan1DF32::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DF32& plan = *plan_res;

#ifdef KEEL_FFT_HAS_ARENA_EXEC
        Arena rt_scratch(16ULL * 1024 * 1024);
        plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward, rt_scratch);
        const double keel_ns = bench_ns_per_op([&]() {
            plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward, rt_scratch);
            g_sink += static_cast<double>(out[0].real());
        });
#else
        plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward);
        const double keel_ns = bench_ns_per_op([&]() {
            plan.exec(in.as_ref(), out.as_mut_ref(), FftDirection::Forward, FftNormalization::Backward);
            g_sink += static_cast<double>(out[0].real());
        });
#endif

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t stride{static_cast<ptrdiff_t>(sizeof(std::complex<float>))};
        const pocketfft::shape_t axes{0};
        const auto* p_in = reinterpret_cast<const std::complex<float>*>(in.data());
        auto* p_out = reinterpret_cast<std::complex<float>*>(out.data());

        pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0f, 1);
        const double pfft_ns = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0f, 1);
            g_sink += static_cast<double>(p_out[0].real());
        });

        std::printf("%8zu | %10.1f | %10.1f | %9.2f | %9.2f | %7.2fx\n",
                    static_cast<size_t>(n), keel_ns, pfft_ns,
                    c2c_gflops(n, keel_ns), c2c_gflops(n, pfft_ns), keel_ns / pfft_ns);
    }
}

void run_rfft_suite() {
    const usize sizes[] = {256, 512, 1024, 2048, 4096, 16384, 480, 960, 1000, 1536};
    std::printf("\n=== 1D RFFT f64 & f32 (exec_rfft vs PocketFFT r2c) ===\n");
    std::printf("%8s | %10s | %10s | %8s || %10s | %10s | %8s\n",
                "N", "keel64 ns", "pfft64 ns", "f64 x", "keel32 ns", "pfft32 ns", "f32 x");
    std::printf("---------+------------+------------+----------++------------+------------+---------\n");

    for (usize n : sizes) {
        const usize half = n / 2 + 1;

        Array<f64> in64(n, 0.0);
        Array<c64> out64(half, c64(0.0, 0.0));
        fill_f64(in64);
        auto p64 = *FftPlan1D::create(n);

        Array<f32> in32(n, 0.0f);
        Array<c32> out32(half, c32(0.0f, 0.0f));
        fill_f32(in32);
        auto p32 = *FftPlan1DF32::create(n);

#ifdef KEEL_FFT_HAS_ARENA_EXEC
        Arena rt_scratch(16ULL * 1024 * 1024);
        const double k64_ns = bench_ns_per_op([&]() {
            p64.exec_rfft(in64.as_ref(), out64.as_mut_ref(), FftNormalization::Backward, rt_scratch);
            g_sink += out64[0].real();
        });
        const double k32_ns = bench_ns_per_op([&]() {
            p32.exec_rfft(in32.as_ref(), out32.as_mut_ref(), FftNormalization::Backward, rt_scratch);
            g_sink += static_cast<double>(out32[0].real());
        });
#else
        const double k64_ns = bench_ns_per_op([&]() {
            p64.exec_rfft(in64.as_ref(), out64.as_mut_ref(), FftNormalization::Backward);
            g_sink += out64[0].real();
        });
        const double k32_ns = bench_ns_per_op([&]() {
            p32.exec_rfft(in32.as_ref(), out32.as_mut_ref(), FftNormalization::Backward);
            g_sink += static_cast<double>(out32[0].real());
        });
#endif

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t s_in64{static_cast<ptrdiff_t>(sizeof(double))};
        const pocketfft::stride_t s_out64{static_cast<ptrdiff_t>(sizeof(std::complex<double>))};
        const pocketfft::stride_t s_in32{static_cast<ptrdiff_t>(sizeof(float))};
        const pocketfft::stride_t s_out32{static_cast<ptrdiff_t>(sizeof(std::complex<float>))};
        const pocketfft::shape_t axes{0};

        const double pf64_ns = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in64, s_out64, axes, pocketfft::FORWARD,
                           in64.data(), reinterpret_cast<std::complex<double>*>(out64.data()), 1.0, 1);
            g_sink += out64[0].real();
        });
        const double pf32_ns = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in32, s_out32, axes, pocketfft::FORWARD,
                           in32.data(), reinterpret_cast<std::complex<float>*>(out32.data()), 1.0f, 1);
            g_sink += static_cast<double>(out32[0].real());
        });

        (void)rfft_gflops(n, k64_ns);
        std::printf("%8zu | %10.1f | %10.1f | %7.2fx || %10.1f | %10.1f | %7.2fx\n",
                    static_cast<size_t>(n), k64_ns, pf64_ns, k64_ns / pf64_ns,
                    k32_ns, pf32_ns, k32_ns / pf32_ns);
    }
}

void run_2d_and_batch_suite() {
    std::printf("\n=== Batched 1D & 2D Transforms (PocketFFT multi-row SIMD active!) ===\n");
    std::printf("%-26s | %11s | %11s | %8s\n", "Workload", "keel (us)", "pfft (us)", "keel/pfft");
    std::printf("---------------------------+-------------+-------------+----------\n");

    // 1. Batched 64 x 1024 C2C f64 & f32 (PocketFFT vectorizes across the 64 batch lanes!)
    {
        const usize b = 64, n = 1024;
        Array<c64> in64(b * n, c64(0.0, 0.0)), out64(b * n, c64(0.0, 0.0));
        fill_c64(in64);
        auto p64 = *FftPlan1D::create(n);
        Arena scratch(16ULL * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n);

        const double k64 = bench_ns_per_op([&]() {
            p64.exec_batch(in64.as_ref(), out64.as_mut_ref(), layout, FftDirection::Forward, FftNormalization::Backward, scratch);
            g_sink += out64[0].re;
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t str{static_cast<ptrdiff_t>(n * sizeof(std::complex<double>)),
                                      static_cast<ptrdiff_t>(sizeof(std::complex<double>))};
        const pocketfft::shape_t axes{1};
        const double pf64 = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<double>*>(in64.data()),
                           reinterpret_cast<std::complex<double>*>(out64.data()), 1.0, 1);
            g_sink += out64[0].re;
        }) / 1e3;
        std::printf("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x1024 C2C f64", k64, pf64, k64 / pf64);
    }
    {
        const usize b = 64, n = 1024;
        Array<c32> in32(b * n, c32(0.0f, 0.0f)), out32(b * n, c32(0.0f, 0.0f));
        fill_c32(in32);
        auto p32 = *FftPlan1DF32::create(n);
        Arena scratch(16ULL * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n);

        const double k32 = bench_ns_per_op([&]() {
            p32.exec_batch(in32.as_ref(), out32.as_mut_ref(), layout, FftDirection::Forward, FftNormalization::Backward, scratch);
            g_sink += static_cast<double>(out32[0].re);
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t str{static_cast<ptrdiff_t>(n * sizeof(std::complex<float>)),
                                      static_cast<ptrdiff_t>(sizeof(std::complex<float>))};
        const pocketfft::shape_t axes{1};
        const double pf32 = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<float>*>(in32.data()),
                           reinterpret_cast<std::complex<float>*>(out32.data()), 1.0f, 1);
            g_sink += static_cast<double>(out32[0].re);
        }) / 1e3;
        std::printf("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x1024 C2C f32", k32, pf32, k32 / pf32);
    }
    // 2.Batch 64 x 960 RFFT f32 (20ms @ 48kHz audio frames!)
    {
        const usize b = 64, n = 960, h = n / 2 + 1;
        Array<f32> in32(b * n, 0.0f);
        Array<c32> out32(b * h, c32(0.0f, 0.0f));
        fill_f32(in32);
        auto p32 = *FftPlan1DF32::create(n);
        Arena scratch(16ULL * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n, n, h);

        const double k32 = bench_ns_per_op([&]() {
            p32.exec_batch_rfft(in32.as_ref(), out32.as_mut_ref(), layout, FftNormalization::Backward, scratch);
            g_sink += static_cast<double>(out32[0].re);
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t s_in{static_cast<ptrdiff_t>(n * sizeof(float)), static_cast<ptrdiff_t>(sizeof(float))};
        const pocketfft::stride_t s_out{static_cast<ptrdiff_t>(h * sizeof(std::complex<float>)),
                                        static_cast<ptrdiff_t>(sizeof(std::complex<float>))};
        const pocketfft::shape_t axes{1};
        const double pf32 = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in, s_out, axes, pocketfft::FORWARD,
                           in32.data(), reinterpret_cast<std::complex<float>*>(out32.data()), 1.0f, 1);
            g_sink += static_cast<double>(out32[0].re);
        }) / 1e3;
        std::printf("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x960 RFFT f32", k32, pf32, k32 / pf32);
    }
    // 3. 2D 256x256 & 512x512 C2C and RFFT
    for (usize dim : {usize{256}, usize{512}}) {
        Array<c64> in64(dim * dim, c64(0.0, 0.0)), out64(dim * dim, c64(0.0, 0.0));
        fill_c64(in64);
        Arena scratch(32ULL * 1024 * 1024);

        const double k2d = bench_ns_per_op([&]() {
            fft_2d(in64.as_ref(), out64.as_mut_ref(), dim, dim, FftStorageOrder::RowMajor,
                   FftDirection::Forward, FftNormalization::Backward, scratch);
            g_sink += out64[0].re;
        }) / 1e3;

        const pocketfft::shape_t shape{dim, dim};
        const pocketfft::stride_t str{static_cast<ptrdiff_t>(dim * sizeof(std::complex<double>)),
                                      static_cast<ptrdiff_t>(sizeof(std::complex<double>))};
        const pocketfft::shape_t axes{0, 1};
        const double pf2d = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<double>*>(in64.data()),
                           reinterpret_cast<std::complex<double>*>(out64.data()), 1.0, 1);
            g_sink += out64[0].re;
        }) / 1e3;

        char label[64];
        std::snprintf(label, sizeof(label), "2D %zux%zu C2C f64", static_cast<size_t>(dim), static_cast<size_t>(dim));
        std::printf("%-26s | %11.2f | %11.2f | %7.2fx\n", label, k2d, pf2d, k2d / pf2d);

        const usize h = dim / 2 + 1;
        Array<f64> rin(dim * dim, 0.0);
        Array<c64> rout(dim * h, c64(0.0, 0.0));
        fill_f64(rin);

        const double kr2d = bench_ns_per_op([&]() {
            rfft_2d(rin.as_ref(), rout.as_mut_ref(), dim, dim, FftStorageOrder::RowMajor,
                    FftNormalization::Backward, scratch);
            g_sink += rout[0].re;
        }) / 1e3;

        const pocketfft::stride_t rs_in{static_cast<ptrdiff_t>(dim * sizeof(double)), static_cast<ptrdiff_t>(sizeof(double))};
        const pocketfft::stride_t rs_out{static_cast<ptrdiff_t>(h * sizeof(std::complex<double>)),
                                         static_cast<ptrdiff_t>(sizeof(std::complex<double>))};
        const double pfr2d = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, rs_in, rs_out, axes, pocketfft::FORWARD,
                           rin.data(), reinterpret_cast<std::complex<double>*>(rout.data()), 1.0, 1);
            g_sink += rout[0].re;
        }) / 1e3;

        std::snprintf(label, sizeof(label), "2D %zux%zu RFFT f64", static_cast<size_t>(dim), static_cast<size_t>(dim));
        std::printf("%-26s | %11.2f | %11.2f | %7.2fx\n", label, kr2d, pfr2d, kr2d / pfr2d);
    }
}

} // namespace

int main() {
    std::printf("keel::fft vs PocketFFT (PocketFFT VLEN: f64=%zu, f32=%zu) — lower ratio is better (<1.00x beats PocketFFT)\n",
                pocketfft::detail::VLEN<double>::val, pocketfft::detail::VLEN<float>::val);
    run_c2c_f64_suite();
    run_c2c_f32_suite();
    run_rfft_suite();
    run_2d_and_batch_suite();
    return g_sink == 123456789.0 ? 1 : 0;
}
