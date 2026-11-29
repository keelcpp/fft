#include "keel/fft.h"
#include "keel/fft_interop_std.h"

#include "keel/arena.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/string.h"

using namespace keel;
using namespace keel::fft;

namespace {

i32 g_tests_passed = 0;
i32 g_tests_failed = 0;

#define TEST_CHECK(cond)                                                                                               \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            keel::eprintln("FAIL: {} ({}:{})", #cond, __FILE__, __LINE__);                                             \
            ++g_tests_failed;                                                                                          \
        } else {                                                                                                       \
            ++g_tests_passed;                                                                                          \
        }                                                                                                              \
    } while (0)

struct Rng {
    u64 state = 0x853C49E6748FEA9BULL;

    u32 next_u32() noexcept {
        const u64 old = state;
        state = old * 6364136223846793005ULL + 1442695040888963407ULL;
        const u32 xorshifted = keel::as<u32>(((old >> 18u) ^ old) >> 27u);
        const u32 rot = keel::as<u32>(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    f64 next_f64() noexcept {
        // Uniform in [-1.0, 1.0]
        return (keel::as<f64>(next_u32()) / 2147483647.5) - 1.0;
    }

    f32 next_f32() noexcept { return keel::as<f32>(next_f64()); }
};

f64 max_abs_diff_c64(ArrayRef<c64> a, ArrayRef<c64> b) noexcept {
    if (a.size() != b.size()) return 1e100;
    f64 m = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 dr = keel::abs(a[i].re - b[i].re);
        const f64 di = keel::abs(a[i].im - b[i].im);
        if (dr > m) m = dr;
        if (di > m) m = di;
    }
    return m;
}

f64 max_abs_diff_c32_vs_c64(ArrayRef<c32> a, ArrayRef<c64> b) noexcept {
    if (a.size() != b.size()) return 1e100;
    f64 m = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 dr = keel::abs(keel::as<f64>(a[i].re) - b[i].re);
        const f64 di = keel::abs(keel::as<f64>(a[i].im) - b[i].im);
        if (dr > m) m = dr;
        if (di > m) m = di;
    }
    return m;
}

f64 max_abs_diff_c32(ArrayRef<c32> a, ArrayRef<c32> b) noexcept {
    if (a.size() != b.size()) return 1e100;
    f64 m = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 dr = keel::abs(keel::as<f64>(a[i].re) - keel::as<f64>(b[i].re));
        const f64 di = keel::abs(keel::as<f64>(a[i].im) - keel::as<f64>(b[i].im));
        if (dr > m) m = dr;
        if (di > m) m = di;
    }
    return m;
}

f64 max_abs_diff_f64(ArrayRef<f64> a, ArrayRef<f64> b) noexcept {
    if (a.size() != b.size()) return 1e100;
    f64 m = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 d = keel::abs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

f64 max_abs_diff_f32(ArrayRef<f32> a, ArrayRef<f32> b) noexcept {
    if (a.size() != b.size()) return 1e100;
    f64 m = 0.0;
    for (usize i = 0; i < a.size(); ++i) {
        const f64 d = keel::abs(keel::as<f64>(a[i]) - keel::as<f64>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

// Exact O(N^2) double-precision DFT reference with modular angle reduction to avoid precision drift.
Array<c64> naive_dft(ArrayRef<c64> x, FftDirection dir,
                           FftNormalization norm = FftNormalization::Backward) {
    const usize n = x.size();
    Array<c64> out(n);
    if (n == 0) return out;

    const f64 sign = keel::as<f64>(keel::to_underlying(dir));
    const f64 two_pi_over_n = 2.0 * kPi / keel::as<f64>(n);
    f64 scale = 1.0;
    if (n > 1) {
        if (norm == FftNormalization::Backward && dir == FftDirection::Inverse) {
            scale = 1.0 / keel::as<f64>(n);
        } else if (norm == FftNormalization::Ortho) {
            scale = 1.0 / keel::sqrt(keel::as<f64>(n));
        }
    }

    for (usize k = 0; k < n; ++k) {
        f64 sum_re = 0.0;
        f64 sum_im = 0.0;
        for (usize j = 0; j < n; ++j) {
            const u64 prod = (keel::as<u64>(k) * keel::as<u64>(j)) % keel::as<u64>(n);
            const f64 angle = sign * two_pi_over_n * keel::as<f64>(prod);
            const f64 wr = keel::cos(angle);
            const f64 wi = keel::sin(angle);
            sum_re += x[j].re * wr - x[j].im * wi;
            sum_im += x[j].re * wi + x[j].im * wr;
        }
        out[k] = c64(sum_re * scale, sum_im * scale);
    }
    return out;
}

void test_complex_and_shift() {
    constexpr c64 a(3.0, -4.0);
    constexpr c64 b(1.5, 2.0);
    static_assert(conj(a) == c64(3.0, 4.0));
    static_assert(norm_sq(a) == 25.0);
    static_assert((a + b) == c64(4.5, -2.0));
    static_assert((a - b) == c64(1.5, -6.0));
    static_assert((a * b) == c64(12.5, 0.0));
    static_assert((-a) == c64(-3.0, 4.0));

    c64 c = a;
    c += b;
    c -= b;
    TEST_CHECK(c == a);
    c *= 2.0;
    c /= 2.0;
    TEST_CHECK(c == a);

    constexpr c32 a32 = static_cast<c32>(a);
    static_assert(a32 == c32(3.0f, -4.0f));
    static_assert(c64(a32) == a);
    static_assert(conj(a32) == c32(3.0f, 4.0f));
    static_assert(norm_sq(a32) == 25.0f);

    // Even and odd fftshift / ifftshift round-trip
    const i32 even_in[6] = {0, 1, 2, 3, 4, 5};
    const i32 even_expected[6] = {3, 4, 5, 0, 1, 2};
    i32 even_shifted[6]{};
    i32 even_back[6]{};
    fftshift_1d<i32>(even_in, even_shifted);
    ifftshift_1d<i32>(even_shifted, even_back);
    for (usize i = 0; i < 6; ++i) {
        TEST_CHECK(even_shifted[i] == even_expected[i]);
        TEST_CHECK(even_back[i] == even_in[i]);
    }

    const i32 odd_in[5] = {0, 1, 2, 3, 4};
    const i32 odd_expected[5] = {3, 4, 0, 1, 2};
    i32 odd_shifted[5]{};
    i32 odd_back[5]{};
    fftshift_1d<i32>(odd_in, odd_shifted);
    ifftshift_1d<i32>(odd_shifted, odd_back);
    for (usize i = 0; i < 5; ++i) {
        TEST_CHECK(odd_shifted[i] == odd_expected[i]);
        TEST_CHECK(odd_back[i] == odd_in[i]);
    }

    // Empty no-op safety
    ArrayRef<c64> empty64{};
    MutArrayRef<c64> mut_empty64{};
    fft_1d_inplace(mut_empty64);
    ifft_1d_inplace(mut_empty64);
    fft_1d(empty64, mut_empty64);
    ifft_1d(empty64, mut_empty64);
    ArrayRef<f64> empty_r64{};
    MutArrayRef<f64> mut_empty_r64{};
    rfft_1d(empty_r64, mut_empty64);
    irfft_1d(empty64, mut_empty_r64, 0);
    TEST_CHECK(true);
}

void test_power_of_two_and_low_level_kernels() {
    Rng rng;
    const usize sizes[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096};

    for (usize n : sizes) {
        Array<c64> in64(n);
        Array<c32> in32(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            in64[i] = c64(re, im);
            in32[i] = c32(keel::as<f32>(re), keel::as<f32>(im));
        }

        // Exact reference computed from both exact f64 input and quantized f32 input
        Array<c64> in32_as_64(n);
        for (usize i = 0; i < n; ++i) {
            in32_as_64[i] = in32[i];
        }
        const Array<c64> ref_fwd64 = naive_dft(in64, FftDirection::Forward, FftNormalization::Backward);
        const Array<c64> ref_inv64 = naive_dft(in64, FftDirection::Inverse, FftNormalization::Backward);
        const Array<c64> ref_fwd32 = naive_dft(in32_as_64, FftDirection::Forward, FftNormalization::Backward);

        // 1. High-level stateless f64 forward + inverse + round-trip
        Array<c64> work64 = in64.clone();
        fft_1d_inplace(work64);
        TEST_CHECK(max_abs_diff_c64(work64, ref_fwd64) < 1e-11);
        ifft_1d_inplace(work64);
        TEST_CHECK(max_abs_diff_c64(work64, in64) < 1e-11);

        Array<c64> inv_direct64(n);
        ifft_1d(in64, inv_direct64);
        TEST_CHECK(max_abs_diff_c64(inv_direct64, ref_inv64) < 1e-11);

        // Ortho normalization round-trip
        Array<c64> ortho64(n);
        fft_1d(in64, ortho64, FftNormalization::Ortho);
        const Array<c64> ref_ortho = naive_dft(in64, FftDirection::Forward, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_c64(ortho64, ref_ortho) < 1e-11);
        ifft_1d_inplace(ortho64, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_c64(ortho64, in64) < 1e-11);

        // 2. High-level stateless f32 forward + inverse round-trip
        // Relative to DFT magnitude (which grows like sqrt(N)), keep strict < 1e-4 bound
        const f64 tol32 = (n <= 1024) ? 5e-5 : 1e-4;
        Array<c32> work32 = in32.clone();
        fft_1d_inplace(work32);
        TEST_CHECK(max_abs_diff_c32_vs_c64(work32, ref_fwd32) < tol32);
        ifft_1d_inplace(work32);
        TEST_CHECK(max_abs_diff_c32(work32, in32) < 1e-5);

        // 3. Explicit FftPlan1D / FftPlan1DF32 unnormalized & ortho checks (f64 & f32)
        {
            auto p64 = FftPlan1D::create(n);
            TEST_CHECK(p64.is_ok() && p64->is_power_of_two() && p64->is_smooth());
            Array<c64> b64 = in64.clone();
            p64->exec_inplace(b64, FftDirection::Forward, FftNormalization::None);
            TEST_CHECK(max_abs_diff_c64(b64, ref_fwd64) < 1e-11);
            p64->exec_inplace(b64, FftDirection::Inverse, FftNormalization::Backward);
            TEST_CHECK(max_abs_diff_c64(b64, in64) < 1e-11);

            auto p32 = FftPlan1DF32::create(n);
            TEST_CHECK(p32.is_ok() && p32->is_power_of_two() && p32->is_smooth());
            Array<c32> b32 = in32.clone();
            p32->exec_inplace(b32, FftDirection::Forward, FftNormalization::None);
            TEST_CHECK(max_abs_diff_c32_vs_c64(b32, ref_fwd32) < tol32);
            p32->exec_inplace(b32, FftDirection::Inverse, FftNormalization::Backward);
            TEST_CHECK(max_abs_diff_c32(b32, in32) < 1e-5);
        }
    }

    // Large threshold check: N = 16384 exercises multi-stage Stockham SoA dispatcher in both f64 and f32
    {
        const usize n = 16384;
        Array<c64> x64(n);
        Array<c32> x32(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            x64[i] = c64(re, im);
            x32[i] = c32(keel::as<f32>(re), keel::as<f32>(im));
        }

        Array<c64> a64 = x64.clone();
        Array<c64> b64(n);
        fft_1d_inplace(a64, FftNormalization::Ortho);
        fft_1d(x64, b64, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_c64(a64, b64) < 1e-12);
        ifft_1d_inplace(a64, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_c64(a64, x64) < 1e-11);

        Array<c32> a32 = x32.clone();
        fft_1d_inplace(a32);
        ifft_1d_inplace(a32);
        TEST_CHECK(max_abs_diff_c32(a32, x32) < 1e-5);
    }
}

void test_bluestein_arbitrary_lengths_and_padding() {
    Rng rng;
    const usize sizes[] = {3, 5, 6, 7, 15, 17, 100, 127, 480, 1000};

    for (usize n : sizes) {
        Array<c64> in64(n);
        Array<c32> in32(n);
        Array<c64> in32_as_64(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            in64[i] = c64(re, im);
            in32[i] = c32(keel::as<f32>(re), keel::as<f32>(im));
            in32_as_64[i] = in32[i];
        }

        const Array<c64> ref_fwd64 = naive_dft(in64, FftDirection::Forward);
        const Array<c64> ref_inv64 = naive_dft(in64, FftDirection::Inverse);
        const Array<c64> ref_fwd32 = naive_dft(in32_as_64, FftDirection::Forward);

        Array<c64> out64(n);
        fft_1d(in64, out64);
        TEST_CHECK(max_abs_diff_c64(out64, ref_fwd64) < 1e-11);

        Array<c64> back64(n);
        ifft_1d(out64, back64);
        TEST_CHECK(max_abs_diff_c64(back64, in64) < 1e-11);

        Array<c64> inv64(n);
        ifft_1d(in64, inv64);
        TEST_CHECK(max_abs_diff_c64(inv64, ref_inv64) < 1e-11);

        // Ortho round-trip on non-pow2
        Array<c64> ortho64 = in64.clone();
        fft_1d_inplace(ortho64, FftNormalization::Ortho);
        ifft_1d_inplace(ortho64, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_c64(ortho64, in64) < 1e-11);

        // f32 Bluestein forward + inverse round-trip
        Array<c32> out32(n);
        fft_1d(in32, out32);
        TEST_CHECK(max_abs_diff_c32_vs_c64(out32, ref_fwd32) < 1e-4);

        Array<c32> back32(n);
        ifft_1d(out32, back32);
        TEST_CHECK(max_abs_diff_c32(back32, in32) < 2e-5);
    }

    // Zero-padding and truncation in fft_1d / ifft_1d (both pow2 and non-pow2 target sizes)
    Array<c64> short_in(11);
    for (usize i = 0; i < 11; ++i) {
        short_in[i] = c64(rng.next_f64(), rng.next_f64());
    }
    for (usize dst_n : {usize{5}, usize{16}, usize{23}}) {
        Array<c64> padded(dst_n, c64(0.0, 0.0));
        const usize copy_n = (short_in.size() < dst_n) ? short_in.size() : dst_n;
        for (usize i = 0; i < copy_n; ++i) padded[i] = short_in[i];

        const Array<c64> ref_f = naive_dft(padded, FftDirection::Forward);
        const Array<c64> ref_i = naive_dft(padded, FftDirection::Inverse);

        Array<c64> got_f(dst_n), got_i(dst_n);
        fft_1d(short_in, got_f);
        ifft_1d(short_in, got_i);
        TEST_CHECK(max_abs_diff_c64(got_f, ref_f) < 1e-11);
        TEST_CHECK(max_abs_diff_c64(got_i, ref_i) < 1e-11);
    }
}

void test_real_fft_and_irfft() {
    Rng rng;
    const usize sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17, 64, 100, 127, 256, 480, 1000, 1024};

    for (usize n : sizes) {
        Array<f64> r64(n);
        Array<f32> r32(n);
        Array<c64> c_ref_in64(n);
        Array<c64> c_ref_in32(n);
        for (usize i = 0; i < n; ++i) {
            const f64 v = rng.next_f64();
            r64[i] = v;
            r32[i] = keel::as<f32>(v);
            c_ref_in64[i] = c64(v, 0.0);
            c_ref_in32[i] = c64(keel::as<f64>(r32[i]), 0.0);
        }

        const Array<c64> ref64 = naive_dft(c_ref_in64, FftDirection::Forward);
        const Array<c64> ref32 = naive_dft(c_ref_in32, FftDirection::Forward);
        const usize half_bins = (n / 2) + 1;

        // f64 fft_1d_real (full N) + rfft_1d (n/2 + 1) + irfft_1d + ifft_1d_symmetric
        Array<c64> full64(n);
        fft_1d_real(r64, full64);
        TEST_CHECK(max_abs_diff_c64(full64, ref64) < 1e-11);
        TEST_CHECK(full64[0].im == 0.0);
        if ((n & 1u) == 0u) {
            TEST_CHECK(full64[n / 2].im == 0.0);
        }

        Array<c64> half64(half_bins);
        rfft_1d(r64, half64);
        TEST_CHECK(max_abs_diff_c64(half64, ArrayRef<c64>(ref64).slice(0, half_bins)) < 1e-11);

        Array<f64> rec64(n);
        irfft_1d(half64, rec64, n);
        TEST_CHECK(max_abs_diff_f64(rec64, r64) < 1e-11);

        // Perturb upper conjugate half & DC/Nyquist imag before symmetric ifft: lower half must win
        Array<c64> noisy_sym64 = full64.clone();
        noisy_sym64[0].im = 99.0;
        if ((n & 1u) == 0u) noisy_sym64[n / 2].im = -77.0;
        for (usize k = half_bins; k < n; ++k) {
            noisy_sym64[k] = c64(123.0, -456.0);
        }
        Array<f64> sym_rec64(n);
        ifft_1d_symmetric(noisy_sym64, sym_rec64);
        TEST_CHECK(max_abs_diff_f64(sym_rec64, r64) < 1e-11);

        // Ortho rfft/irfft round-trip
        Array<c64> half_ortho64(half_bins);
        rfft_1d(r64, half_ortho64, FftNormalization::Ortho);
        Array<f64> rec_ortho64(n);
        irfft_1d(half_ortho64, rec_ortho64, n, FftNormalization::Ortho);
        TEST_CHECK(max_abs_diff_f64(rec_ortho64, r64) < 1e-11);

        // f32 fft_1d_real + rfft_1d + irfft_1d + ifft_1d_symmetric
        Array<c32> full32(n);
        fft_1d_real(r32, full32);
        TEST_CHECK(max_abs_diff_c32_vs_c64(full32, ref32) < 1e-4);

        Array<c32> half32(half_bins);
        rfft_1d(r32, half32);
        TEST_CHECK(max_abs_diff_c32_vs_c64(half32, ArrayRef<c64>(ref32).slice(0, half_bins)) < 1e-4);

        Array<f32> rec32(n);
        irfft_1d(half32, rec32, n);
        TEST_CHECK(max_abs_diff_f32(rec32, r32) < 2e-5);

        Array<f32> sym_rec32(n);
        ifft_1d_symmetric(full32, sym_rec32);
        TEST_CHECK(max_abs_diff_f32(sym_rec32, r32) < 2e-5);
    }

    // Zero-padded odd/even real input into pow2 fft_1d_real (exercises packed half-length zero-pad path)
    for (usize src_len : {usize{7}, usize{8}, usize{9}}) {
        Array<f64> r_short(src_len);
        Array<c64> c_padded(32, c64(0.0, 0.0));
        for (usize i = 0; i < src_len; ++i) {
            r_short[i] = rng.next_f64();
            c_padded[i] = c64(r_short[i], 0.0);
        }
        const Array<c64> ref = naive_dft(c_padded, FftDirection::Forward);
        Array<c64> got(32);
        fft_1d_real(r_short, got);
        TEST_CHECK(max_abs_diff_c64(got, ref) < 1e-11);
    }
}

struct CountingCtx {
    Allocator* upstream = nullptr;
    usize alloc_calls = 0;
};

void* counting_alloc(void* ctx, usize size, usize align) noexcept {
    auto* c = static_cast<CountingCtx*>(ctx);
    ++c->alloc_calls;
    return c->upstream->alloc(c->upstream->ctx, size, align);
}

void* counting_realloc(void* ctx, void* ptr, usize old_size, usize new_size, usize align) noexcept {
    auto* c = static_cast<CountingCtx*>(ctx);
    ++c->alloc_calls;
    return c->upstream->realloc(c->upstream->ctx, ptr, old_size, new_size, align);
}

void counting_free(void* ctx, void* ptr, usize size, usize align) noexcept {
    auto* c = static_cast<CountingCtx*>(ctx);
    c->upstream->free(c->upstream->ctx, ptr, size, align);
}

void test_plans_arena_and_zero_exec_allocations() {
    Rng rng;

    // Invalid n == 0 or overflowing n > 2^30 returns InvalidArgument
    auto bad64 = FftPlan1D::create(0);
    TEST_CHECK(bad64.is_err() && bad64.error().code == ErrorCode::InvalidArgument);
    auto bad64_huge = FftPlan1D::create((usize{1} << 30) + 1);
    TEST_CHECK(bad64_huge.is_err() && bad64_huge.error().code == ErrorCode::InvalidArgument);
    auto bad32 = FftPlan1DF32::create(0);
    TEST_CHECK(bad32.is_err() && bad32.error().code == ErrorCode::InvalidArgument);
    auto bad32_huge = FftPlan1DF32::create((usize{1} << 30) + 1);
    TEST_CHECK(bad32_huge.is_err() && bad32_huge.error().code == ErrorCode::InvalidArgument);

    // Custom Arena allocator routing + move + clone + multi-call reuse
    Arena custom_arena(2 * 1024 * 1024);
    const usize used_before = custom_arena.used();
    auto p_pow2_res = FftPlan1D::create(512, custom_arena.allocator());
    auto p_blue_res = FftPlan1D::create(127, custom_arena.allocator());
    auto p_f32_res = FftPlan1DF32::create(256, custom_arena.allocator());
    TEST_CHECK(p_pow2_res.is_ok() && p_blue_res.is_ok() && p_f32_res.is_ok());
    TEST_CHECK(custom_arena.used() > used_before);

    FftPlan1D plan_pow2 = keel::move(*p_pow2_res);
    TEST_CHECK(p_pow2_res->empty() && p_pow2_res->size() == 0);
    TEST_CHECK(plan_pow2.size() == 512 && plan_pow2.is_power_of_two());
    TEST_CHECK(plan_pow2.allocator() == custom_arena.allocator());

    FftPlan1D plan_blue = keel::move(*p_blue_res);
    TEST_CHECK(plan_blue.size() == 127 && !plan_blue.is_power_of_two());

    FftPlan1D cloned_blue = plan_blue.clone(custom_arena.allocator());
    TEST_CHECK(cloned_blue.size() == 127 && cloned_blue.allocator() == custom_arena.allocator());

    // Pre-allocate work buffers before installing the counting default allocator
    Array<c64> c512(512), c512_out(512);
    Array<f64> r512(512), r512_out(512);
    Array<c64> h512(257);
    for (usize i = 0; i < 512; ++i) {
        r512[i] = rng.next_f64();
        c512[i] = c64(r512[i], rng.next_f64());
    }

    Array<c64> c127(127), c127_orig(127);
    Array<f64> r127(127), r127_out(127);
    Array<c64> h127(64);
    for (usize i = 0; i < 127; ++i) {
        r127[i] = rng.next_f64();
        c127[i] = c64(r127[i], rng.next_f64());
        c127_orig[i] = c127[i];
    }

    Array<c32> c256(256), c256_orig(256);
    for (usize i = 0; i < 256; ++i) {
        c256[i] = c32(rng.next_f32(), rng.next_f32());
        c256_orig[i] = c256[i];
    }

    // Warm up thread-local scratch arena once, then verify ZERO heap allocations across repeated plan executions!
    (void)get_scratch();

    Allocator* prev_default = default_allocator();
    CountingCtx count_ctx{.upstream = prev_default, .alloc_calls = 0};
    Allocator counting{
        .alloc = &counting_alloc,
        .realloc = &counting_realloc,
        .free = &counting_free,
        .ctx = &count_ctx,
    };
    const usize arena_used_before_exec = custom_arena.used();
    set_default_allocator(&counting);

    for (i32 iter = 0; iter < 4; ++iter) {
        plan_pow2.exec(c512, c512_out, FftDirection::Forward);
        plan_pow2.exec_inplace(c512_out, FftDirection::Inverse);
        plan_pow2.exec_rfft(r512, h512);
        plan_pow2.exec_irfft(h512, r512_out);

        cloned_blue.exec_inplace(c127, FftDirection::Forward);
        cloned_blue.exec_inplace(c127, FftDirection::Inverse);
        cloned_blue.exec_rfft(r127, h127);
        cloned_blue.exec_irfft(h127, r127_out);

        p_f32_res->exec_inplace(c256, FftDirection::Forward);
        p_f32_res->exec_inplace(c256, FftDirection::Inverse);
    }

    set_default_allocator(prev_default);

    TEST_CHECK(count_ctx.alloc_calls == 0);
    TEST_CHECK(custom_arena.used() == arena_used_before_exec);
    TEST_CHECK(max_abs_diff_c64(c512_out, c512) < 1e-11);
    TEST_CHECK(max_abs_diff_f64(r512_out, r512) < 1e-11);
    TEST_CHECK(max_abs_diff_c64(c127, c127_orig) < 1e-11);
    TEST_CHECK(max_abs_diff_f64(r127_out, r127) < 1e-11);
    TEST_CHECK(max_abs_diff_c32(c256, c256_orig) < 1e-5);
}

void test_strided_nd_batches() {
    Rng rng;

    // 3D tensor shape [4, 6, 5]: covers pow2 (4), even non-pow2 (6), and odd prime (5) axes!
    const usize dims[3] = {4, 6, 5};
    const usize total = dims[0] * dims[1] * dims[2];

    Array<c64> tensor64(total);
    Array<c32> tensor32(total);
    Array<f64> rtensor64(total);
    Array<f32> rtensor32(total);
    for (usize i = 0; i < total; ++i) {
        const f64 re = rng.next_f64();
        const f64 im = rng.next_f64();
        tensor64[i] = c64(re, im);
        tensor32[i] = c32(keel::as<f32>(re), keel::as<f32>(im));
        rtensor64[i] = re;
        rtensor32[i] = keel::as<f32>(re);
    }

    // Test both Column-Major and Row-Major across axes 0, 1, 2, with exact, zero-padded (+2 -> 6,8,7 or 8), and truncated (-1) lengths
    for (bool col_major : {true, false}) {
        for (usize axis = 0; axis < 3; ++axis) {
            const usize axis_len = dims[axis];
            const usize target_lens[3] = {axis_len, usize{8}, axis_len - 1};

            for (usize target_n : target_lens) {
                const FftBatchLayout layout = col_major
                                                  ? FftBatchLayout::from_col_major(dims, axis, target_n)
                                                  : FftBatchLayout::from_row_major(dims, axis, target_n);

                usize out_dims[3] = {dims[0], dims[1], dims[2]};
                out_dims[axis] = target_n;
                const usize out_total = out_dims[0] * out_dims[1] * out_dims[2];

                Array<c64> batch_out64(out_total);
                fft_batch(tensor64, batch_out64, layout, FftDirection::Forward);

                Array<c32> batch_out32(out_total);
                fft_batch(tensor32, batch_out32, layout, FftDirection::Forward);

                Array<c64> batch_real_out64(out_total);
                fft_batch_real(rtensor64, batch_real_out64, layout);

                // Verify every fiber against 1D fft_1d / fft_1d_real
                const usize use_len = (axis_len < target_n) ? axis_len : target_n;
                Array<c64> slice_in(axis_len);
                Array<c64> slice_exp(target_n);
                Array<c64> slice_got(target_n);
                Array<f64> rslice_in(axis_len);
                Array<c64> rslice_exp(target_n);
                Array<c64> rslice_got(target_n);

                for (usize o = 0; o < layout.outer_count; ++o) {
                    for (usize i = 0; i < layout.inner_count; ++i) {
                        const usize in_base = o * layout.outer_src_step + i * layout.inner_step;
                        const usize out_base = o * layout.outer_dst_step + i * layout.inner_step;
                        for (usize k = 0; k < axis_len; ++k) {
                            slice_in[k] = tensor64[in_base + k * layout.elem_stride];
                            rslice_in[k] = rtensor64[in_base + k * layout.elem_stride];
                        }
                        (void)use_len;
                        fft_1d(slice_in, slice_exp);
                        fft_1d_real(rslice_in, rslice_exp);

                        for (usize k = 0; k < target_n; ++k) {
                            slice_got[k] = batch_out64[out_base + k * layout.effective_dst_stride()];
                            rslice_got[k] = batch_real_out64[out_base + k * layout.effective_dst_stride()];
                        }
                        TEST_CHECK(max_abs_diff_c64(slice_got, slice_exp) < 1e-11);
                        TEST_CHECK(max_abs_diff_c64(rslice_got, rslice_exp) < 1e-11);
                    }
                }

                // When target_n == axis_len, verify full C2C, RFFT/IRFFT, and Symmetric IFFT round-trips!
                if (target_n == axis_len) {
                    // In-place aliased fft_batch(buf, buf, layout) must match out-of-place
                    Array<c64> inplace64 = tensor64.clone();
                    fft_batch(inplace64, inplace64, layout, FftDirection::Forward);
                    TEST_CHECK(max_abs_diff_c64(inplace64, batch_out64) < 1e-12);

                    Array<c64> inv_out64(total);
                    ifft_batch(batch_out64, inv_out64, layout);
                    TEST_CHECK(max_abs_diff_c64(inv_out64, tensor64) < 1e-11);

                    Array<c32> inv_out32(total);
                    ifft_batch(batch_out32, inv_out32, layout);
                    TEST_CHECK(max_abs_diff_c32(inv_out32, tensor32) < 2e-5);

                    Array<f64> sym_rec64(total);
                    ifft_batch_symmetric(batch_real_out64, sym_rec64, layout);
                    TEST_CHECK(max_abs_diff_f64(sym_rec64, rtensor64) < 1e-11);

                    // Half-spectrum rfft_batch -> irfft_batch round-trip (f64 & f32)
                    const usize half_bins = (axis_len / 2) + 1;
                    usize half_dims[3] = {dims[0], dims[1], dims[2]};
                    half_dims[axis] = half_bins;
                    const usize half_total = half_dims[0] * half_dims[1] * half_dims[2];

                    const FftBatchLayout rfft_layout =
                        col_major ? FftBatchLayout::from_col_major(dims, axis, axis_len, half_bins)
                                  : FftBatchLayout::from_row_major(dims, axis, axis_len, half_bins);
                    const FftBatchLayout irfft_layout =
                        col_major ? FftBatchLayout::from_col_major(half_dims, axis, axis_len, axis_len)
                                  : FftBatchLayout::from_row_major(half_dims, axis, axis_len, axis_len);

                    Array<c64> half_spec64(half_total);
                    rfft_batch(rtensor64, half_spec64, rfft_layout);
                    Array<f64> rfft_rec64(total);
                    irfft_batch(half_spec64, rfft_rec64, irfft_layout);
                    TEST_CHECK(max_abs_diff_f64(rfft_rec64, rtensor64) < 1e-11);

                    Array<c32> half_spec32(half_total);
                    rfft_batch(rtensor32, half_spec32, rfft_layout);
                    Array<f32> rfft_rec32(total);
                    irfft_batch(half_spec32, rfft_rec32, irfft_layout);
                    TEST_CHECK(max_abs_diff_f32(rfft_rec32, rtensor32) < 2e-5);
                }
            }
        }
    }
}

void test_std_complex_interop() {
    Rng rng;
    constexpr usize kLen = 64;
    std::complex<f64> buf64[kLen]{};  // keel-lint: ignore
    std::complex<f64> orig64[kLen]{}; // keel-lint: ignore
    std::complex<f32> buf32[kLen]{};  // keel-lint: ignore
    std::complex<f32> orig32[kLen]{}; // keel-lint: ignore

    for (usize i = 0; i < kLen; ++i) {
        const f64 re = rng.next_f64();
        const f64 im = rng.next_f64();
        buf64[i] = std::complex<f64>(re, im); // keel-lint: ignore
        orig64[i] = buf64[i];
        buf32[i] = std::complex<f32>(keel::as<f32>(re), keel::as<f32>(im)); // keel-lint: ignore
        orig32[i] = buf32[i];
    }

    const c64 converted = from_std_complex(buf64[0]);
    TEST_CHECK(to_std_complex(converted) == buf64[0]);

    fft_1d_inplace(std::span<std::complex<f64>>(buf64, kLen));  // keel-lint: ignore
    ifft_1d_inplace(std::span<std::complex<f64>>(buf64, kLen)); // keel-lint: ignore
    TEST_CHECK(max_abs_diff_c64(as_complex_ref(buf64, kLen), as_complex_ref(orig64, kLen)) < 1e-11);

    std::complex<f32> spec32[kLen]{}; // keel-lint: ignore
    std::complex<f32> rec32[kLen]{};  // keel-lint: ignore
    fft_1d(std::span<const std::complex<f32>>(buf32, kLen), std::span<std::complex<f32>>(spec32, kLen));  // keel-lint: ignore
    ifft_1d(std::span<const std::complex<f32>>(spec32, kLen), std::span<std::complex<f32>>(rec32, kLen)); // keel-lint: ignore
    TEST_CHECK(max_abs_diff_c32(as_complex_ref(rec32, kLen), as_complex_ref(orig32, kLen)) < 1e-5);

    Array<c64> keel_arr(8, c64(1.25, -0.5));
    auto std_span = to_std_complex_span(MutArrayRef<c64>(keel_arr));
    TEST_CHECK(std_span.size() == 8 && std_span[0] == std::complex<f64>(1.25, -0.5)); // keel-lint: ignore
}

void test_smooth_mixed_radix_and_universal_even_rfft() {
    Rng rng;

    // 1. Exhaustive check for all lengths N = 1..48 (covers all radices 2,3,4,5,8, primes, 2*prime, odd composites)
    for (usize n = 1; n <= 48; ++n) {
        Array<c64> in64(n);
        Array<f64> r64(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            in64[i] = c64(re, rng.next_f64());
            r64[i] = re;
        }
        const Array<c64> ref = naive_dft(in64, FftDirection::Forward);
        Array<c64> out(n), rec_c(n);
        fft_1d(in64, out);
        ifft_1d(out, rec_c);
        TEST_CHECK(max_abs_diff_c64(out, ref) < 1e-11);
        TEST_CHECK(max_abs_diff_c64(rec_c, in64) < 1e-11);

        Array<c64> half(rfft_spectrum_len(n));
        Array<f64> rec_r(n);
        rfft_1d(r64, half);
        irfft_1d(half, rec_r, n);
        TEST_CHECK(max_abs_diff_f64(rec_r, r64) < 1e-11);
    }

    // 2. Smooth {2, 3, 5} sizes + 2*prime (254 = 2*127)
    const usize special_sizes[] = {75, 96, 120, 125, 180, 240, 254, 360, 480, 625, 720, 960, 1000, 1536, 2160};
    for (usize n : special_sizes) {
        auto p64 = FftPlan1D::create(n);
        auto p32 = FftPlan1DF32::create(n);
        TEST_CHECK(p64.is_ok() && p32.is_ok());
        if (n == 254) {
            TEST_CHECK(!p64->is_smooth() && p64->algorithm() == FftAlgorithm::Bluestein);
        } else {
            TEST_CHECK(p64->is_smooth() && p64->algorithm() == FftAlgorithm::Stockham);
        }

        Array<c64> c64_in(n), c64_mid(n), c64_rec(n);
        Array<f64> r64_in(n), r64_rec(n);
        Array<c32> c32_in(n), c32_mid(n), c32_rec(n);
        Array<f32> r32_in(n), r32_rec(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            c64_in[i] = c64(re, im);
            r64_in[i] = re;
            c32_in[i] = c32(as<f32>(re), as<f32>(im));
            r32_in[i] = as<f32>(re);
        }

        p64->exec(c64_in, c64_mid, FftDirection::Forward);
        p64->exec(c64_mid, c64_rec, FftDirection::Inverse);
        TEST_CHECK(max_abs_diff_c64(c64_rec, c64_in) < 1e-11);

        p32->exec(c32_in, c32_mid, FftDirection::Forward);
        p32->exec(c32_mid, c32_rec, FftDirection::Inverse);
        TEST_CHECK(max_abs_diff_c32(c32_rec, c32_in) < 5e-5f);

        Array<c64> h64(rfft_spectrum_len(n));
        p64->exec_rfft(r64_in, h64);
        p64->exec_irfft(h64, r64_rec);
        TEST_CHECK(max_abs_diff_f64(r64_rec, r64_in) < 1e-11);

        Array<c32> h32(rfft_spectrum_len(n));
        p32->exec_rfft(r32_in, h32);
        p32->exec_irfft(h32, r32_rec);
        TEST_CHECK(max_abs_diff_f32(r32_rec, r32_in) < 5e-5f);
    }
}

void test_2d_transforms_shifts_and_aliasing() {
    Rng rng;

    // 1. In-place aliased 1D fftshift / ifftshift
    for (usize n : {usize{1}, usize{6}, usize{7}, usize{16}, usize{19}}) {
        Array<i32> orig(n), out_sep(n), out_alias(n);
        for (usize i = 0; i < n; ++i) {
            orig[i] = as<i32>(i * 3 + 1);
            out_alias[i] = orig[i];
        }
        fftshift_1d(ArrayRef<i32>(orig), MutArrayRef<i32>(out_sep));
        fftshift_1d(ArrayRef<i32>(out_alias), MutArrayRef<i32>(out_alias));
        for (usize i = 0; i < n; ++i) {
            TEST_CHECK(out_sep[i] == out_alias[i]);
        }
        ifftshift_1d(ArrayRef<i32>(out_alias), MutArrayRef<i32>(out_alias));
        for (usize i = 0; i < n; ++i) {
            TEST_CHECK(out_alias[i] == orig[i]);
        }
    }

    // 2. 2D C2C, RFFT2, IRFFT2, and 2D shifts in both ColMajor & RowMajor (including >=64 padded transpose path)
    struct Shape2D {
        usize r;
        usize c;
    };
    const Shape2D shapes[] = {{1, 9}, {7, 1}, {6, 10}, {15, 12}, {64, 64}, {66, 70}};
    for (const Shape2D sh : shapes) {
        const usize total = sh.r * sh.c;
        Array<c64> cin64(total);
        Array<f64> rin64(total);
        Array<c32> cin32(total);
        Array<f32> rin32(total);
        for (usize i = 0; i < total; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            cin64[i] = c64(re, im);
            rin64[i] = re;
            cin32[i] = c32(as<f32>(re), as<f32>(im));
            rin32[i] = as<f32>(re);
        }

        for (FftStorageOrder ord : {FftStorageOrder::ColMajor, FftStorageOrder::RowMajor}) {
            const usize dims[2] = {sh.r, sh.c};
            const FftBatchLayout ax0 = (ord == FftStorageOrder::ColMajor)
                                           ? FftBatchLayout::from_col_major(dims, 0)
                                           : FftBatchLayout::from_row_major(dims, 0);
            const FftBatchLayout ax1 = (ord == FftStorageOrder::ColMajor)
                                           ? FftBatchLayout::from_col_major(dims, 1)
                                           : FftBatchLayout::from_row_major(dims, 1);

            Array<c64> tmp_b(total), ref_2d(total);
            fft_batch(cin64, tmp_b, ax0, FftDirection::Forward);
            fft_batch(tmp_b, ref_2d, ax1, FftDirection::Forward);

            Array<c64> got_2d(total), rec_2d(total);
            fft_2d(cin64, got_2d, sh.r, sh.c, ord, FftDirection::Forward);
            TEST_CHECK(max_abs_diff_c64(got_2d, ref_2d) < 1e-11);

            ifft_2d(got_2d, rec_2d, sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_c64(rec_2d, cin64) < 1e-11);

            Array<c64> inp_2d = cin64.clone();
            fft_2d_inplace(inp_2d, sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_c64(inp_2d, ref_2d) < 1e-11);
            ifft_2d_inplace(inp_2d, sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_c64(inp_2d, cin64) < 1e-11);

            // RFFT2 / IRFFT2 f64 & f32
            const usize hcount = rfft_2d_complex_count(sh.r, sh.c, ord);
            Array<c64> h2d_64(hcount);
            Array<f64> rrec_64(total);
            rfft_2d(rin64, h2d_64, sh.r, sh.c, ord);
            irfft_2d(h2d_64, rrec_64, sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_f64(rrec_64, rin64) < 1e-11);

            Array<c32> h2d_32(hcount);
            Array<f32> rrec_32(total);
            rfft_2d(rin32, h2d_32, sh.r, sh.c, ord);
            irfft_2d(h2d_32, rrec_32, sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_f32(rrec_32, rin32) < 5e-5f);

            // 2D shift out-of-place vs in-place + round-trip
            Array<c64> sh_sep(total), sh_inp = cin64.clone();
            fftshift_2d(ArrayRef<c64>(cin64), MutArrayRef<c64>(sh_sep), sh.r, sh.c, ord);
            fftshift_2d(ArrayRef<c64>(sh_inp), MutArrayRef<c64>(sh_inp), sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_c64(sh_sep, sh_inp) == 0.0);
            ifftshift_2d(ArrayRef<c64>(sh_inp), MutArrayRef<c64>(sh_inp), sh.r, sh.c, ord);
            TEST_CHECK(max_abs_diff_c64(sh_inp, cin64) == 0.0);
        }
    }

    // 3. Aliased `fft_batch` when `target_fft_len > input_len` (expanding slices inside shared buffer!)
    {
        const usize batch = 4, in_len = 5, pad_len = 8;
        Array<c64> shared(batch * pad_len, c64(0.0, 0.0));
        Array<c64> sep_in(batch * in_len), sep_out(batch * pad_len);
        for (usize b = 0; b < batch; ++b) {
            for (usize k = 0; k < in_len; ++k) {
                const c64 v(rng.next_f64(), rng.next_f64());
                sep_in[b * in_len + k] = v;
                shared[b * in_len + k] = v;
            }
        }
        const FftBatchLayout layout = FftBatchLayout::contiguous(batch, in_len, pad_len, pad_len);
        fft_batch(sep_in, sep_out, layout, FftDirection::Forward);
        fft_batch(ArrayRef<c64>(shared.data(), batch * in_len), MutArrayRef<c64>(shared), layout, FftDirection::Forward);
        TEST_CHECK(max_abs_diff_c64(shared, sep_out) < 1e-12);
    }

    // 4. Raw-byte-buffer aliasing in `rfft_batch` & `irfft_batch` (`T*` and `Complex<T>*` sharing memory!)
    {
        for (usize n : {usize{12}, usize{15}}) {
            const usize batch = 4;
            const usize half_bins = rfft_spectrum_len(n);
            const usize raw_bytes = batch * half_bins * sizeof(c64);
            alignas(64) u8 raw_buf[4 * 9 * sizeof(c64)]{};
            TEST_CHECK(raw_bytes <= sizeof(raw_buf));

            Array<f64> sep_real(batch * n);
            auto* aliased_real = reinterpret_cast<f64*>(raw_buf);
            auto* aliased_half = reinterpret_cast<c64*>(raw_buf);
            for (usize i = 0; i < batch * n; ++i) {
                const f64 v = rng.next_f64();
                sep_real[i] = v;
                aliased_real[i] = v;
            }

            const FftBatchLayout rfft_l = FftBatchLayout::contiguous(batch, n, n, half_bins);
            const FftBatchLayout irfft_l = FftBatchLayout::contiguous(batch, half_bins, n, n);

            Array<c64> sep_half(batch * half_bins);
            rfft_batch(sep_real, sep_half, rfft_l);
            rfft_batch(ArrayRef<f64>(aliased_real, batch * n),
                       MutArrayRef<c64>(aliased_half, batch * half_bins), rfft_l);
            TEST_CHECK(max_abs_diff_c64(ArrayRef<c64>(aliased_half, batch * half_bins), sep_half) < 1e-12);

            irfft_batch(ArrayRef<c64>(aliased_half, batch * half_bins),
                        MutArrayRef<f64>(aliased_real, batch * n), irfft_l);
            TEST_CHECK(max_abs_diff_f64(ArrayRef<f64>(aliased_real, batch * n), sep_real) < 1e-11);
        }
    }
}

void test_rt_arena_scratch_and_lru_cache() {
    Rng rng;

    // 1. Exact `scratch_bytes()` budget on explicit real-time Arena (zero overflow, zero heap allocations)
    for (usize n : {usize{16}, usize{127}, usize{254}, usize{960}, usize{1024}}) {
        auto plan_res = FftPlan1D::create(n);
        TEST_CHECK(plan_res.is_ok());
        const FftPlan1D& plan = *plan_res;

        const usize budget = (plan.scratch_bytes() > 0) ? plan.scratch_bytes() : 4096;
        Arena rt_scratch(budget);
        // Pre-touch arena so pages are committed before entering simulated RT callback
        {
            ArenaTemp warm = rt_scratch.begin_temp();
            (void)warm.alloc_slice<u8>(plan.scratch_bytes(), 64);
        }

        Array<c64> cin(n), cout(n);
        Array<f64> rin(n), rout(n);
        Array<c64> half(rfft_spectrum_len(n)), rfull(n);
        for (usize i = 0; i < n; ++i) {
            const f64 v = rng.next_f64();
            rin[i] = v;
            cin[i] = c64(v, rng.next_f64());
        }

        Allocator* prev_default = default_allocator();
        CountingCtx count_ctx{.upstream = prev_default, .alloc_calls = 0};
        Allocator counting{.alloc = &counting_alloc, .realloc = &counting_realloc, .free = &counting_free, .ctx = &count_ctx};
        set_default_allocator(&counting);

        plan.exec(cin, cout, FftDirection::Forward, FftNormalization::Backward, rt_scratch);
        plan.exec_inplace(cout, FftDirection::Inverse, FftNormalization::Backward, rt_scratch);
        plan.exec_rfft(rin, half, FftNormalization::Backward, rt_scratch);
        plan.exec_irfft(half, rout, FftNormalization::Backward, rt_scratch);
        plan.exec_real_to_complex(rin, rfull, FftNormalization::Backward, rt_scratch);
        plan.exec_symmetric_ifft(rfull, rout, FftNormalization::Backward, rt_scratch);

        set_default_allocator(prev_default);

        TEST_CHECK(count_ctx.alloc_calls == 0);
        TEST_CHECK(rt_scratch.overflow_used() == 0);
        TEST_CHECK(rt_scratch.used() == 0);
        TEST_CHECK(max_abs_diff_c64(cout, cin) < 1e-11);
        TEST_CHECK(max_abs_diff_f64(rout, rin) < 1e-11);
    }

    // 2. Bounded LRU plan cache stress (> 2x capacity distinct lengths)
    for (usize n = 67; n <= 140; ++n) {
        Array<c64> buf(n);
        for (usize i = 0; i < n; ++i) buf[i] = c64(as<f64>(i + 1), -0.5 * as<f64>(i));
        Array<c64> orig = buf.clone();
        fft_1d_inplace(buf);
        ifft_1d_inplace(buf);
        TEST_CHECK(max_abs_diff_c64(buf, orig) < 1e-11);
    }
}

void test_stockham_planned_pow2_batches_and_padding() {
    Rng rng;
    const usize sizes[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};

    for (usize n : sizes) {
        const usize batch = 5;
        const usize half_bins = (n >> 1) + 1;
        Array<f64> r_in(n * batch);
        Array<f32> r32_in(n * batch);
        for (usize i = 0; i < n * batch; ++i) {
            r_in[i] = rng.next_f64();
            r32_in[i] = as<f32>(r_in[i]);
        }

        const usize dims[2] = {n, batch};
        const FftBatchLayout full_l = FftBatchLayout::from_col_major(ArrayRef<usize>(dims, 2), 0, n, n);
        const FftBatchLayout half_l = FftBatchLayout::from_col_major(ArrayRef<usize>(dims, 2), 0, n, half_bins);

        Array<c64> full_out(n * batch);
        Array<c64> half_out(half_bins * batch);
        Array<f64> rt_out(n * batch);
        fft_batch_real(r_in, full_out, full_l, FftNormalization::Backward);
        rfft_batch(r_in, half_out, half_l, FftNormalization::Backward);
        const FftBatchLayout ir_l = FftBatchLayout::contiguous(batch, half_bins, n, n);
        irfft_batch(half_out, rt_out, ir_l, FftNormalization::Backward);

        TEST_CHECK(max_abs_diff_f64(rt_out, r_in) < 1e-11);

        Array<c32> full32(n * batch);
        Array<c32> half32(half_bins * batch);
        Array<f32> rt32(n * batch);
        fft_batch_real(r32_in, full32, full_l, FftNormalization::Backward);
        rfft_batch(r32_in, half32, half_l, FftNormalization::Backward);
        irfft_batch(half32, rt32, ir_l, FftNormalization::Backward);
        TEST_CHECK(max_abs_diff_f32(rt32, r32_in) < 1e-4f);

        if (n >= 8) {
            for (usize in_len : {n - 3, n - 2}) {
                Array<f64> pad_in(in_len * 3);
                for (usize i = 0; i < pad_in.size(); ++i) pad_in[i] = rng.next_f64();
                const FftBatchLayout pl = FftBatchLayout::contiguous(3, in_len, n, n);
                Array<c64> pad_out(n * 3);
                fft_batch_real(pad_in, pad_out, pl, FftNormalization::Backward);
                Array<c64> single_ref(n);
                fft_1d_real(ArrayRef<f64>(pad_in.data() + 2 * in_len, in_len), single_ref);
                TEST_CHECK(max_abs_diff_c64(ArrayRef<c64>(pad_out.data() + 2 * n, n), single_ref) < 1e-12);
            }
        }
    }
}

template <typename T>
bool write_bin(keel::StringRef dir, keel::StringRef name, ArrayRef<T> arr) {
    keel::String path = keel::format("{}/{}", dir, name);
    ArrayRef<u8> bytes(reinterpret_cast<const u8*>(arr.data()), arr.size() * sizeof(T));
    return keel::fs_write_file(path, bytes).is_ok();
}

i32 dump_reference(keel::StringRef dir) {
    Rng rng;

    // 1. 1D transforms across pow2, smooth {2,3,5} (480, 960, 1536), 2*prime (254), and odd prime lengths
    const usize sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 100, 127, 254, 255, 256, 480, 513, 960, 1000, 1024, 1025, 1536, 4096, 16384};
    for (usize n : sizes) {
        Array<c64> c64_in(n);
        Array<c32> c32_in(n);
        Array<f64> r64_in(n);
        Array<f32> r32_in(n);
        for (usize i = 0; i < n; ++i) {
            const f64 re = rng.next_f64();
            const f64 im = rng.next_f64();
            c64_in[i] = c64(re, im);
            c32_in[i] = c32(as<f32>(re), as<f32>(im));
            r64_in[i] = re;
            r32_in[i] = as<f32>(re);
        }

        Array<c64> fwd64(n), inv64(n), ortho64(n), rfull64(n);
        Array<c64> rhalf64((n >> 1) + 1);
        Array<f64> ir64(n);
        fft_1d(c64_in, fwd64, FftNormalization::Backward);
        ifft_1d(c64_in, inv64, FftNormalization::Backward);
        fft_1d(c64_in, ortho64, FftNormalization::Ortho);
        fft_1d_real(r64_in, rfull64, FftNormalization::Backward);
        rfft_1d(r64_in, rhalf64, FftNormalization::Backward);
        irfft_1d(rhalf64, ir64, n, FftNormalization::Backward);

        Array<c32> fwd32(n), rhalf32((n >> 1) + 1);
        Array<f32> ir32(n);
        fft_1d(c32_in, fwd32, FftNormalization::Backward);
        rfft_1d(r32_in, rhalf32, FftNormalization::Backward);
        irfft_1d(rhalf32, ir32, n, FftNormalization::Backward);

        if (!write_bin(dir, keel::format("c64_in_{}.bin", n), ArrayRef<c64>(c64_in))) return 2;
        if (!write_bin(dir, keel::format("c64_fwd_{}.bin", n), ArrayRef<c64>(fwd64))) return 2;
        if (!write_bin(dir, keel::format("c64_inv_{}.bin", n), ArrayRef<c64>(inv64))) return 2;
        if (!write_bin(dir, keel::format("c64_ortho_{}.bin", n), ArrayRef<c64>(ortho64))) return 2;
        if (!write_bin(dir, keel::format("r64_in_{}.bin", n), ArrayRef<f64>(r64_in))) return 2;
        if (!write_bin(dir, keel::format("r64_full_{}.bin", n), ArrayRef<c64>(rfull64))) return 2;
        if (!write_bin(dir, keel::format("r64_half_{}.bin", n), ArrayRef<c64>(rhalf64))) return 2;
        if (!write_bin(dir, keel::format("r64_irfft_{}.bin", n), ArrayRef<f64>(ir64))) return 2;
        if (!write_bin(dir, keel::format("c32_in_{}.bin", n), ArrayRef<c32>(c32_in))) return 2;
        if (!write_bin(dir, keel::format("c32_fwd_{}.bin", n), ArrayRef<c32>(fwd32))) return 2;
        if (!write_bin(dir, keel::format("r32_in_{}.bin", n), ArrayRef<f32>(r32_in))) return 2;
        if (!write_bin(dir, keel::format("r32_half_{}.bin", n), ArrayRef<c32>(rhalf32))) return 2;
        if (!write_bin(dir, keel::format("r32_irfft_{}.bin", n), ArrayRef<f32>(ir32))) return 2;
    }

    // 2. Zero-padding and truncation (input len 11 -> target 5, 16, 23)
    {
        Array<c64> pad_in(11);
        for (usize i = 0; i < 11; ++i) pad_in[i] = c64(rng.next_f64(), rng.next_f64());
        if (!write_bin(dir, "pad_in.bin", ArrayRef<c64>(pad_in))) return 2;
        for (usize dst_n : {usize{5}, usize{16}, usize{23}}) {
            Array<c64> out(dst_n);
            fft_1d(pad_in, out);
            if (!write_bin(dir, keel::format("pad_out_{}.bin", dst_n), ArrayRef<c64>(out))) return 2;
        }
    }

    // 3. 3D strided batches [4, 6, 5] in both column-major and row-major across all 3 axes
    {
        const usize dims[3] = {4, 6, 5};
        const usize total = 120;
        Array<c64> t64(total);
        Array<f64> rt64(total);
        for (usize i = 0; i < total; ++i) {
            const f64 re = rng.next_f64();
            t64[i] = c64(re, rng.next_f64());
            rt64[i] = re;
        }
        if (!write_bin(dir, "t3d_c64.bin", ArrayRef<c64>(t64))) return 2;
        if (!write_bin(dir, "t3d_r64.bin", ArrayRef<f64>(rt64))) return 2;
        for (usize axis = 0; axis < 3; ++axis) {
            const FftBatchLayout col_l = FftBatchLayout::from_col_major(dims, axis);
            const FftBatchLayout row_l = FftBatchLayout::from_row_major(dims, axis);
            Array<c64> col_out(total), row_out(total), col_real(total), row_real(total);
            fft_batch(t64, col_out, col_l, FftDirection::Forward);
            fft_batch(t64, row_out, row_l, FftDirection::Forward);
            fft_batch_real(rt64, col_real, col_l);
            fft_batch_real(rt64, row_real, row_l);
            if (!write_bin(dir, keel::format("t3d_col_ax{}.bin", axis), ArrayRef<c64>(col_out))) return 2;
            if (!write_bin(dir, keel::format("t3d_row_ax{}.bin", axis), ArrayRef<c64>(row_out))) return 2;
            if (!write_bin(dir, keel::format("t3d_col_real_ax{}.bin", axis), ArrayRef<c64>(col_real))) return 2;
            if (!write_bin(dir, keel::format("t3d_row_real_ax{}.bin", axis), ArrayRef<c64>(row_real))) return 2;
        }
    }

    // 4. 2D transforms [18, 30] in ColMajor & RowMajor (C2C + RFFT2 + IRFFT2)
    {
        const usize r = 18, c = 30, tot = r * c;
        Array<c64> c2d(tot), c2d_col(tot), c2d_row(tot);
        Array<f64> r2d(tot), ir_col(tot), ir_row(tot);
        Array<c64> rh_col(rfft_2d_complex_count(r, c, FftStorageOrder::ColMajor));
        Array<c64> rh_row(rfft_2d_complex_count(r, c, FftStorageOrder::RowMajor));
        for (usize i = 0; i < tot; ++i) {
            const f64 re = rng.next_f64();
            c2d[i] = c64(re, rng.next_f64());
            r2d[i] = re;
        }
        fft_2d(c2d, c2d_col, r, c, FftStorageOrder::ColMajor);
        fft_2d(c2d, c2d_row, r, c, FftStorageOrder::RowMajor);
        rfft_2d(r2d, rh_col, r, c, FftStorageOrder::ColMajor);
        irfft_2d(rh_col, ir_col, r, c, FftStorageOrder::ColMajor);
        rfft_2d(r2d, rh_row, r, c, FftStorageOrder::RowMajor);
        irfft_2d(rh_row, ir_row, r, c, FftStorageOrder::RowMajor);

        if (!write_bin(dir, "t2d_c64.bin", ArrayRef<c64>(c2d))) return 2;
        if (!write_bin(dir, "t2d_r64.bin", ArrayRef<f64>(r2d))) return 2;
        if (!write_bin(dir, "t2d_col_c2c.bin", ArrayRef<c64>(c2d_col))) return 2;
        if (!write_bin(dir, "t2d_row_c2c.bin", ArrayRef<c64>(c2d_row))) return 2;
        if (!write_bin(dir, "t2d_col_rfft.bin", ArrayRef<c64>(rh_col))) return 2;
        if (!write_bin(dir, "t2d_row_rfft.bin", ArrayRef<c64>(rh_row))) return 2;
        if (!write_bin(dir, "t2d_col_irfft.bin", ArrayRef<f64>(ir_col))) return 2;
        if (!write_bin(dir, "t2d_row_irfft.bin", ArrayRef<f64>(ir_row))) return 2;
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && keel::StringRef(argv[1]) == "--dump-ref") {
        return dump_reference(keel::StringRef(argv[2]));
    }

    test_complex_and_shift();
    test_power_of_two_and_low_level_kernels();
    test_bluestein_arbitrary_lengths_and_padding();
    test_real_fft_and_irfft();
    test_plans_arena_and_zero_exec_allocations();
    test_strided_nd_batches();
    test_std_complex_interop();
    test_smooth_mixed_radix_and_universal_even_rfft();
    test_2d_transforms_shifts_and_aliasing();
    test_rt_arena_scratch_and_lru_cache();
    test_stockham_planned_pow2_batches_and_padding();

    if (g_tests_failed != 0) {
        keel::eprintln("{} test check(s) FAILED ({} passed)", g_tests_failed, g_tests_passed);
        return 1;
    }
    keel::println("All {} keel::fft test checks passed.", g_tests_passed);
    return 0;
}
