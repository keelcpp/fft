#include "keel/algo.h"
#include "keel/fft.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/time.h"

#ifndef POCKETFFT_CACHE_SIZE
#define POCKETFFT_CACHE_SIZE 32
#endif
#ifndef POCKETFFT_NO_MULTITHREADING
#define POCKETFFT_NO_MULTITHREADING
#endif
#include "pocketfft_hdronly.h"

#include <complex> // keel-lint: ignore

using namespace keel;
using namespace keel::fft;

namespace {

volatile f64 g_sink = 0.0;

template <typename Fn>
f64 bench_ns_per_op(Fn&& fn, f64 target_batch_ms = 12.0, i32 trials = 7) {
    fn();
    fn();

    i32 iters = 1;
    for (;;) {
        const u64 t0 = monotonic_ns();
        for (i32 i = 0; i < iters; ++i) {
            fn();
        }
        const u64 t1 = monotonic_ns();
        const f64 ms = as<f64>(t1 - t0) * 1.0e-6;
        if (ms >= 2.0 || iters >= (1 << 20)) {
            if (ms > 0.0) {
                const f64 scaled = as<f64>(iters) * (target_batch_ms / ms);
                iters = keel::max(i32{1}, keel::min(i32{1} << 22, as<i32>(scaled)));
            }
            break;
        }
        iters *= 4;
    }

    f64 samples[15];
    const i32 n_trials = keel::min(trials, i32{15});
    for (i32 t = 0; t < n_trials; ++t) {
        const u64 t0 = monotonic_ns();
        for (i32 i = 0; i < iters; ++i) {
            fn();
        }
        const u64 t1 = monotonic_ns();
        const f64 ns = as<f64>(t1 - t0);
        samples[t] = ns / as<f64>(iters);
    }
    keel::sort(samples, samples + n_trials);
    return samples[n_trials >= 5 ? 1 : 0];
}

f64 c2c_gflops(usize n, f64 ns) {
    if (n <= 1 || ns <= 0.0) return 0.0;
    const f64 ops = 5.0 * as<f64>(n) * keel::log2(as<f64>(n));
    return ops / ns;
}

f64 rfft_gflops(usize n, f64 ns) {
    if (n <= 1 || ns <= 0.0) return 0.0;
    const f64 ops = 2.5 * as<f64>(n) * keel::log2(as<f64>(n));
    return ops / ns;
}

void fill_c64(Array<c64>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const f64 x = as<f64>(i) * 0.137;
        buf[i] = c64(keel::cos(x), keel::sin(x * 1.7));
    }
}

void fill_c32(Array<c32>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        const f32 x = as<f32>(i) * 0.137f;
        buf[i] = c32(keel::cos(x), keel::sin(x * 1.7f));
    }
}

void fill_f64(Array<f64>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        buf[i] = keel::cos(as<f64>(i) * 0.213) + 0.5 * keel::sin(as<f64>(i) * 0.071);
    }
}

void fill_f32(Array<f32>& buf) {
    for (usize i = 0; i < buf.size(); ++i) {
        buf[i] = keel::cos(as<f32>(i) * 0.213f) + 0.5f * keel::sin(as<f32>(i) * 0.071f);
    }
}

void run_c2c_f64_suite() {
    const usize sizes[] = {16, 64, 256, 512, 1024, 2048, 4096, 16384, 65536, 480, 960, 1000, 1536, 127, 1009};
    keel::print("\n=== 1D C2C Forward f64 (FftPlan1D vs PocketFFT) ===\n");
    keel::print("%8s | %10s | %10s | %9s | %9s | %8s\n",
                "N", "keel (ns)", "pfft (ns)", "keel GF/s", "pfft GF/s", "keel/pfft");
    keel::print("---------+------------+------------+-----------+-----------+----------\n");

    for (usize n : sizes) {
        Array<c64> in(n, c64(0.0, 0.0));
        Array<c64> out(n, c64(0.0, 0.0));
        fill_c64(in);

        auto plan_res = FftPlan1D::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1D& plan = *plan_res;

        Arena rt_scratch(usize{16} * 1024 * 1024);
        keel::discard(plan.exec(in.as_ref(), FftDirection::Forward, FftNormalization::Backward, out.as_mut_ref(), rt_scratch));
        const f64 keel_ns = bench_ns_per_op([&]() {
            keel::discard(plan.exec(in.as_ref(), FftDirection::Forward, FftNormalization::Backward, out.as_mut_ref(), rt_scratch));
            g_sink += out[0].real();
        });

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t stride{as<isize>(sizeof(std::complex<f64>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{0};
        const auto* p_in = reinterpret_cast<const std::complex<f64>*>(in.data()); // keel-lint: ignore
        auto* p_out = reinterpret_cast<std::complex<f64>*>(out.data()); // keel-lint: ignore

        pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0, 1);
        const f64 pfft_ns = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0, 1);
            g_sink += p_out[0].real();
        });

        Array<c64> k_chk(n, c64(0.0, 0.0));
        keel::discard(plan.exec(in.as_ref(), FftDirection::Forward, FftNormalization::Backward, k_chk.as_mut_ref()));
        f64 max_err = 0.0;
        for (usize i = 0; i < n; ++i) {
            const f64 dr = k_chk[i].re - p_out[i].real();
            const f64 di = k_chk[i].im - p_out[i].imag();
            max_err = keel::max(max_err, keel::hypot(dr, di));
        }
        KEEL_ASSERT(max_err < 1e-9);

        keel::print("%8zu | %10.1f | %10.1f | %9.2f | %9.2f | %7.2fx\n",
                    n, keel_ns, pfft_ns,
                    c2c_gflops(n, keel_ns), c2c_gflops(n, pfft_ns), keel_ns / pfft_ns);
    }
}

void run_c2c_f32_suite() {
    const usize sizes[] = {16, 64, 256, 512, 1024, 2048, 4096, 16384, 65536, 480, 960, 1000, 1536, 127, 1009};
    keel::print("\n=== 1D C2C Forward f32 (FftPlan1DF32 vs PocketFFT) ===\n");
    keel::print("%8s | %10s | %10s | %9s | %9s | %8s\n",
                "N", "keel (ns)", "pfft (ns)", "keel GF/s", "pfft GF/s", "keel/pfft");
    keel::print("---------+------------+------------+-----------+-----------+----------\n");

    for (usize n : sizes) {
        Array<c32> in(n, c32(0.0f, 0.0f));
        Array<c32> out(n, c32(0.0f, 0.0f));
        fill_c32(in);

        auto plan_res = FftPlan1DF32::create(n);
        KEEL_ASSERT(plan_res.is_ok());
        const FftPlan1DF32& plan = *plan_res;

        Arena rt_scratch(usize{16} * 1024 * 1024);
        keel::discard(plan.exec(in.as_ref(), FftDirection::Forward, FftNormalization::Backward, out.as_mut_ref(), rt_scratch));
        const f64 keel_ns = bench_ns_per_op([&]() {
            keel::discard(plan.exec(in.as_ref(), FftDirection::Forward, FftNormalization::Backward, out.as_mut_ref(), rt_scratch));
            g_sink += as<f64>(out[0].real());
        });

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t stride{as<isize>(sizeof(std::complex<f32>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{0};
        const auto* p_in = reinterpret_cast<const std::complex<f32>*>(in.data()); // keel-lint: ignore
        auto* p_out = reinterpret_cast<std::complex<f32>*>(out.data()); // keel-lint: ignore

        pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0f, 1);
        const f64 pfft_ns = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, stride, stride, axes, pocketfft::FORWARD, p_in, p_out, 1.0f, 1);
            g_sink += as<f64>(p_out[0].real());
        });

        keel::print("%8zu | %10.1f | %10.1f | %9.2f | %9.2f | %7.2fx\n",
                    n, keel_ns, pfft_ns,
                    c2c_gflops(n, keel_ns), c2c_gflops(n, pfft_ns), keel_ns / pfft_ns);
    }
}

void run_rfft_suite() {
    const usize sizes[] = {256, 512, 1024, 2048, 4096, 16384, 480, 960, 1000, 1536};
    keel::print("\n=== 1D RFFT f64 & f32 (exec_rfft vs PocketFFT r2c) ===\n");
    keel::print("%8s | %10s | %10s | %8s || %10s | %10s | %8s\n",
                "N", "keel64 ns", "pfft64 ns", "f64 x", "keel32 ns", "pfft32 ns", "f32 x");
    keel::print("---------+------------+------------+----------++------------+------------+---------\n");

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

        Arena rt_scratch(usize{16} * 1024 * 1024);
        const f64 k64_ns = bench_ns_per_op([&]() {
            keel::discard(p64.exec_rfft(in64.as_ref(), FftNormalization::Backward, out64.as_mut_ref(), rt_scratch));
            g_sink += out64[0].real();
        });
        const f64 k32_ns = bench_ns_per_op([&]() {
            keel::discard(p32.exec_rfft(in32.as_ref(), FftNormalization::Backward, out32.as_mut_ref(), rt_scratch));
            g_sink += as<f64>(out32[0].real());
        });

        const pocketfft::shape_t shape{n};
        const pocketfft::stride_t s_in64{as<isize>(sizeof(f64))};
        const pocketfft::stride_t s_out64{as<isize>(sizeof(std::complex<f64>))}; // keel-lint: ignore
        const pocketfft::stride_t s_in32{as<isize>(sizeof(f32))};
        const pocketfft::stride_t s_out32{as<isize>(sizeof(std::complex<f32>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{0};

        const f64 pf64_ns = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in64, s_out64, axes, pocketfft::FORWARD,
                           in64.data(), reinterpret_cast<std::complex<f64>*>(out64.data()), 1.0, 1); // keel-lint: ignore
            g_sink += out64[0].real();
        });
        const f64 pf32_ns = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in32, s_out32, axes, pocketfft::FORWARD,
                           in32.data(), reinterpret_cast<std::complex<f32>*>(out32.data()), 1.0f, 1); // keel-lint: ignore
            g_sink += as<f64>(out32[0].real());
        });

        keel::discard(rfft_gflops(n, k64_ns));
        keel::print("%8zu | %10.1f | %10.1f | %7.2fx || %10.1f | %10.1f | %7.2fx\n",
                    n, k64_ns, pf64_ns, k64_ns / pf64_ns,
                    k32_ns, pf32_ns, k32_ns / pf32_ns);
    }
}

void run_2d_and_batch_suite() {
    keel::print("\n=== Batched 1D & 2D Transforms (PocketFFT multi-row SIMD active!) ===\n");
    keel::print("%-26s | %11s | %11s | %8s\n", "Workload", "keel (us)", "pfft (us)", "keel/pfft");
    keel::print("---------------------------+-------------+-------------+----------\n");

    {
        const usize b = 64, n = 1024;
        Array<c64> in64(b * n, c64(0.0, 0.0)), out64(b * n, c64(0.0, 0.0));
        fill_c64(in64);
        auto p64 = *FftPlan1D::create(n);
        Arena scratch(usize{16} * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n);

        const f64 k64 = bench_ns_per_op([&]() {
            keel::discard(p64.exec_batch(in64.as_ref(), layout, FftDirection::Forward, FftNormalization::Backward, out64.as_mut_ref(), scratch));
            g_sink += out64[0].re;
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t str{as<isize>(n * sizeof(std::complex<f64>)), // keel-lint: ignore
                                      as<isize>(sizeof(std::complex<f64>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{1};
        const f64 pf64 = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<f64>*>(in64.data()), // keel-lint: ignore
                           reinterpret_cast<std::complex<f64>*>(out64.data()), 1.0, 1); // keel-lint: ignore
            g_sink += out64[0].re;
        }) / 1e3;
        keel::print("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x1024 C2C f64", k64, pf64, k64 / pf64);
    }
    {
        const usize b = 64, n = 1024;
        Array<c32> in32(b * n, c32(0.0f, 0.0f)), out32(b * n, c32(0.0f, 0.0f));
        fill_c32(in32);
        auto p32 = *FftPlan1DF32::create(n);
        Arena scratch(usize{16} * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n);

        const f64 k32 = bench_ns_per_op([&]() {
            keel::discard(p32.exec_batch(in32.as_ref(), layout, FftDirection::Forward, FftNormalization::Backward, out32.as_mut_ref(), scratch));
            g_sink += as<f64>(out32[0].re);
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t str{as<isize>(n * sizeof(std::complex<f32>)), // keel-lint: ignore
                                      as<isize>(sizeof(std::complex<f32>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{1};
        const f64 pf32 = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<f32>*>(in32.data()), // keel-lint: ignore
                           reinterpret_cast<std::complex<f32>*>(out32.data()), 1.0f, 1); // keel-lint: ignore
            g_sink += as<f64>(out32[0].re);
        }) / 1e3;
        keel::print("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x1024 C2C f32", k32, pf32, k32 / pf32);
    }
    {
        const usize b = 64, n = 960, h = n / 2 + 1;
        Array<f32> in32(b * n, 0.0f);
        Array<c32> out32(b * h, c32(0.0f, 0.0f));
        fill_f32(in32);
        auto p32 = *FftPlan1DF32::create(n);
        Arena scratch(usize{16} * 1024 * 1024);
        const auto layout = FftBatchLayout::contiguous(b, n, n, h);

        const f64 k32 = bench_ns_per_op([&]() {
            keel::discard(p32.exec_batch_rfft(in32.as_ref(), layout, FftNormalization::Backward, out32.as_mut_ref(), scratch));
            g_sink += as<f64>(out32[0].re);
        }) / 1e3;

        const pocketfft::shape_t shape{b, n};
        const pocketfft::stride_t s_in{as<isize>(n * sizeof(f32)), as<isize>(sizeof(f32))};
        const pocketfft::stride_t s_out{as<isize>(h * sizeof(std::complex<f32>)), // keel-lint: ignore
                                        as<isize>(sizeof(std::complex<f32>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{1};
        const f64 pf32 = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, s_in, s_out, axes, pocketfft::FORWARD,
                           in32.data(), reinterpret_cast<std::complex<f32>*>(out32.data()), 1.0f, 1); // keel-lint: ignore
            g_sink += as<f64>(out32[0].re);
        }) / 1e3;
        keel::print("%-26s | %11.2f | %11.2f | %7.2fx\n", "Batch 64x960 RFFT f32", k32, pf32, k32 / pf32);
    }
    for (usize dim : {usize{256}, usize{512}}) {
        Array<c64> in64(dim * dim, c64(0.0, 0.0)), out64(dim * dim, c64(0.0, 0.0));
        fill_c64(in64);
        Arena scratch(usize{32} * 1024 * 1024);

        const f64 k2d = bench_ns_per_op([&]() {
            keel::discard(fft_2d(RowMatRef<c64>(in64.as_ref(), dim, dim),
                                 FftDirection::Forward, FftNormalization::Backward,
                                 MutRowMatRef<c64>(out64.as_mut_ref(), dim, dim), scratch));
            g_sink += out64[0].re;
        }) / 1e3;

        const pocketfft::shape_t shape{dim, dim};
        const pocketfft::stride_t str{as<isize>(dim * sizeof(std::complex<f64>)), // keel-lint: ignore
                                      as<isize>(sizeof(std::complex<f64>))}; // keel-lint: ignore
        const pocketfft::shape_t axes{0, 1};
        const f64 pf2d = bench_ns_per_op([&]() {
            pocketfft::c2c(shape, str, str, axes, pocketfft::FORWARD,
                           reinterpret_cast<const std::complex<f64>*>(in64.data()), // keel-lint: ignore
                           reinterpret_cast<std::complex<f64>*>(out64.data()), 1.0, 1); // keel-lint: ignore
            g_sink += out64[0].re;
        }) / 1e3;

        char label[64];
        keel::discard(keel::format_buf(label, sizeof(label), "2D %zux%zu C2C f64", dim, dim));
        keel::print("%-26s | %11.2f | %11.2f | %7.2fx\n", label, k2d, pf2d, k2d / pf2d);

        const usize h = dim / 2 + 1;
        Array<f64> rin(dim * dim, 0.0);
        Array<c64> rout(dim * h, c64(0.0, 0.0));
        fill_f64(rin);

        const f64 kr2d = bench_ns_per_op([&]() {
            keel::discard(rfft_2d(RowMatRef<f64>(rin.as_ref(), dim, dim),
                                  FftNormalization::Backward,
                                  MutRowMatRef<c64>(rout.as_mut_ref(), dim, h), scratch));
            g_sink += rout[0].re;
        }) / 1e3;

        const pocketfft::stride_t rs_in{as<isize>(dim * sizeof(f64)), as<isize>(sizeof(f64))};
        const pocketfft::stride_t rs_out{as<isize>(h * sizeof(std::complex<f64>)), // keel-lint: ignore
                                         as<isize>(sizeof(std::complex<f64>))}; // keel-lint: ignore
        const f64 pfr2d = bench_ns_per_op([&]() {
            pocketfft::r2c(shape, rs_in, rs_out, axes, pocketfft::FORWARD,
                           rin.data(), reinterpret_cast<std::complex<f64>*>(rout.data()), 1.0, 1); // keel-lint: ignore
            g_sink += rout[0].re;
        }) / 1e3;

        keel::discard(keel::format_buf(label, sizeof(label), "2D %zux%zu RFFT f64", dim, dim));
        keel::print("%-26s | %11.2f | %11.2f | %7.2fx\n", label, kr2d, pfr2d, kr2d / pfr2d);
    }
}

} // namespace

int main() {
    keel::print("keel::fft vs PocketFFT (PocketFFT VLEN: f64=%zu, f32=%zu) — lower ratio is better (<1.00x beats PocketFFT)\n",
                pocketfft::detail::VLEN<f64>::val, pocketfft::detail::VLEN<f32>::val);
    run_c2c_f64_suite();
    run_c2c_f32_suite();
    run_rfft_suite();
    run_2d_and_batch_suite();
    return g_sink == 123456789.0 ? 1 : 0;
}
