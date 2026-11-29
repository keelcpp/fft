#pragma once

#include "keel/fft.h"
#include "keel/math.h"

namespace keel::fft::detail {

inline constexpr usize kMaxFftLen = usize{1} << 30;
inline constexpr usize kMaxStockhamStages = 32;

// Exact mathematical constants for Radix-3, Radix-5, and Radix-8 butterflies
inline constexpr f64 kSqrt2Over2 = 0.707106781186547524400844362104849039;
inline constexpr f64 kSqrt3Over2 = 0.866025403784438646763723170752936183;
inline constexpr f64 kCos2Pi5    = 0.309016994374947424102293417182819059;
inline constexpr f64 kSin2Pi5    = 0.951056516295153572116439333379382143;
inline constexpr f64 kCos4Pi5    = -0.809016994374947424102293417182819059;
inline constexpr f64 kSin4Pi5    = 0.587785252292473129168705954639072768;

struct StockhamStage {
    u8 radix = 0;       // 2, 3, 4, 5, or 8
    usize l = 1;        // inner contiguous length
    usize m = 1;        // outer group count: n == radix * l * m
    usize tw_off = 0;   // offset into plan's SoA stage twiddles ((radix - 1) * l entries when l > 1)
};

[[nodiscard]] constexpr bool is_pow2(usize n) noexcept {
    return n > 0 && (n & (n - 1)) == 0;
}

[[nodiscard]] constexpr bool checked_mul(usize a, usize b, usize& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > Limits<usize>::kMax / b) {
        return false;
    }
    out = a * b;
    return true;
}

[[nodiscard]] constexpr bool checked_add(usize a, usize b, usize& out) noexcept {
    if (a > Limits<usize>::kMax - b) {
        return false;
    }
    out = a + b;
    return true;
}

// Rounds `n` up to a 64-byte SIMD boundary and adds one 64-byte cache line for `n >= 256`
// so `re` and `im` (and ping-pong SoA buffers) never collide in the same L1D/L2 cache set on powers of two.
template <typename T>
[[nodiscard]] constexpr usize soa_skew_stride(usize n) noexcept {
    constexpr usize kVecElems = 64 / sizeof(T);
    const usize aligned = (n + kVecElems - 1) & ~(kVecElems - 1);
    return (n >= 256) ? (aligned + kVecElems) : aligned;
}

// Checks whether `n` factors purely into `{2, 3, 5}` and builds the optimal Stockham stage list:
// - Stage 0 (`l = 1`): picks radix in `{4, 2, 3, 5}` for native SIMD interleaved stores
// - Subsequent power-of-2 factors: puts `4`/`2` before `8` so Radix-8 runs at large contiguous `l >= 4`
// - Followed by factors of `3` and `5` at maximum contiguous `l`.
[[nodiscard]] inline bool build_stockham_stages(usize n,
                                                StockhamStage (&stages)[kMaxStockhamStages],
                                                usize& stage_count,
                                                usize& total_twiddles) noexcept {
    stage_count = 0;
    total_twiddles = 0;
    if (n <= 1) return true;

    usize rem = n;
    usize c2 = 0;
    usize c3 = 0;
    usize c5 = 0;
    while ((rem & 1) == 0) {
        rem >>= 1;
        ++c2;
    }
    while (rem % 3 == 0) {
        rem /= 3;
        ++c3;
    }
    while (rem % 5 == 0) {
        rem /= 5;
        ++c5;
    }
    if (rem != 1) {
        return false;
    }

    u8 radices[kMaxStockhamStages]{};
    usize rcount = 0;

    if (n == 8) {
        radices[rcount++] = 8;
        c2 = 0;
    } else {
        // Pick Stage 0 (`l == 1`) with native SIMD interleave support (`4`, `2`, `3`, else `5`)
        if (c2 >= 2) {
            radices[rcount++] = 4;
            c2 -= 2;
        } else if (c2 == 1) {
            radices[rcount++] = 2;
            c2 = 0;
        } else if (c3 >= 1) {
            radices[rcount++] = 3;
            --c3;
        } else if (c5 >= 1) {
            radices[rcount++] = 5;
            --c5;
        }

        // Decompose remaining `2^c2` into `{2, 4}` followed by `8`s (minimizing total passes while keeping `l` large)
        usize actual_r8 = 0;
        usize rem2 = 0;
        if (c2 > 0) {
            actual_r8 = c2 / 3;
            rem2 = c2 % 3;
            if (rem2 == 1 && actual_r8 >= 1) {
                --actual_r8;
                rem2 += 3;
            }
        }
        if ((rem2 & 1) != 0) {
            radices[rcount++] = 2;
            --rem2;
        }
        while (rem2 >= 2) {
            radices[rcount++] = 4;
            rem2 -= 2;
        }
        for (usize i = 0; i < actual_r8; ++i) {
            radices[rcount++] = 8;
        }

        for (usize i = 0; i < c3; ++i) {
            radices[rcount++] = 3;
        }
        for (usize i = 0; i < c5; ++i) {
            radices[rcount++] = 5;
        }
    }

    usize l = 1;
    usize tw_cursor = 0;
    for (usize s = 0; s < rcount; ++s) {
        const u8 r = radices[s];
        const usize m = n / (l * as<usize>(r));
        const usize tw_len = (l > 1) ? (as<usize>(r - 1) * l) : 0;
        stages[s] = StockhamStage{
            .radix = r,
            .l = l,
            .m = m,
            .tw_off = tw_cursor,
        };
        tw_cursor += tw_len;
        l *= as<usize>(r);
    }
    stage_count = rcount;
    total_twiddles = tw_cursor;
    return true;
}

// Smallest `{2, 3, 5}`-smooth number `>= min_len` divisible by 4 (ideal convolution length for Bluestein).
[[nodiscard]] inline usize next_smooth_235_mul4(usize min_len) noexcept {
    if (min_len <= 4) return 4;
    usize best = Limits<usize>::kMax;
    for (usize p5 = 1; p5 < best; ) {
        for (usize p35 = p5; p35 < best; ) {
            // Multiply by powers of 2 (at least 4) until >= min_len
            if (p35 <= Limits<usize>::kMax / 4) {
                usize cand = p35 * 4;
                while (cand < min_len && cand <= Limits<usize>::kMax / 2) {
                    cand *= 2;
                }
                if (cand >= min_len && cand < best) {
                    best = cand;
                }
            }
            if (p35 > Limits<usize>::kMax / 3) break;
            p35 *= 3;
        }
        if (p5 > Limits<usize>::kMax / 5) break;
        p5 *= 5;
    }
    return best;
}

template <typename T>
[[nodiscard]] inline T compute_norm_scale(usize n, FftDirection dir, FftNormalization norm) noexcept {
    if (n == 0) return T(1);
    switch (norm) {
        case FftNormalization::None:
            return T(1);
        case FftNormalization::Backward:
            return (dir == FftDirection::Inverse) ? (T(1) / as<T>(n)) : T(1);
        case FftNormalization::Ortho:
            return T(1) / as<T>(keel::sqrt(as<f64>(n)));
    }
    return T(1);
}

// ============================================================================
// Backend Dispatch Entry Points (Implemented by Highway SIMD or Portable C++20)
// ============================================================================

// Single-pass AoS -> AoS transform for `stages.size() == 1` (`n` in `{2, 3, 4, 5, 8}`) or `n == 16`.
void fft_small_codelet_f64(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept;
void fft_small_codelet_f32(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept;

// Multi-stage Stockham pipeline: AoS `src` -> SoA ping-pong (`buf0`, `buf1`) -> AoS `dst` (with fused `scale`).
void stockham_exec_aos_f64(const c64* src, c64* dst,
                           const StockhamStage* stages, usize stage_count,
                           const f64* tw_re, const f64* tw_im,
                           f64* scratch_base, usize skew_stride,
                           FftDirection dir, f64 scale) noexcept;

void stockham_exec_aos_f32(const c32* src, c32* dst,
                           const StockhamStage* stages, usize stage_count,
                           const f32* tw_re, const f32* tw_im,
                           f32* scratch_base, usize skew_stride,
                           FftDirection dir, f32 scale) noexcept;

// Multi-stage (or 1-stage) Stockham: AoS `src` -> SoA `(dst_re, dst_im)` (unscaled, used by RFFT).
void stockham_exec_aos_to_soa_f64(const c64* src, f64* dst_re, f64* dst_im,
                                  const StockhamStage* stages, usize stage_count,
                                  const f64* tw_re, const f64* tw_im,
                                  f64* scratch_tmp_re, f64* scratch_tmp_im,
                                  FftDirection dir) noexcept;

void stockham_exec_aos_to_soa_f32(const c32* src, f32* dst_re, f32* dst_im,
                                  const StockhamStage* stages, usize stage_count,
                                  const f32* tw_re, const f32* tw_im,
                                  f32* scratch_tmp_re, f32* scratch_tmp_im,
                                  FftDirection dir) noexcept;

// Multi-stage (or 1-stage) Stockham: mutable SoA `(src_re, src_im)` -> AoS `dst` with fused `scale` (used by IRFFT).
void stockham_exec_soa_to_aos_f64(f64* src_re, f64* src_im, c64* dst,
                                  const StockhamStage* stages, usize stage_count,
                                  const f64* tw_re, const f64* tw_im,
                                  f64* scratch_tmp_re, f64* scratch_tmp_im,
                                  FftDirection dir, f64 scale) noexcept;

void stockham_exec_soa_to_aos_f32(f32* src_re, f32* src_im, c32* dst,
                                  const StockhamStage* stages, usize stage_count,
                                  const f32* tw_re, const f32* tw_im,
                                  f32* scratch_tmp_re, f32* scratch_tmp_im,
                                  FftDirection dir, f32 scale) noexcept;

// Pure SoA -> SoA Stockham (unscaled, used inside Bluestein convolution).
void stockham_exec_soa_f64(f64* io_re, f64* io_im,
                           const StockhamStage* stages, usize stage_count,
                           const f64* tw_re, const f64* tw_im,
                           f64* scratch_tmp_re, f64* scratch_tmp_im,
                           FftDirection dir) noexcept;

void stockham_exec_soa_f32(f32* io_re, f32* io_im,
                           const StockhamStage* stages, usize stage_count,
                           const f32* tw_re, const f32* tw_im,
                           f32* scratch_tmp_re, f32* scratch_tmp_im,
                           FftDirection dir) noexcept;

// Vectorized Bluestein helpers (SoA chirp `chirp_re, chirp_im` = `exp(+i * pi * k^2 / n)` for Forward `conj` / Inverse).
void bluestein_pre_chirp_f64(const c64* src, usize src_len, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept;
void bluestein_pre_chirp_f32(const c32* src, usize src_len, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept;

void bluestein_pointwise_mul_f64(f64* u_re, f64* u_im,
                                 const f64* vf_re, const f64* vf_im,
                                 usize conv_m, FftDirection dir) noexcept;
void bluestein_pointwise_mul_f32(f32* u_re, f32* u_im,
                                 const f32* vf_re, const f32* vf_im,
                                 usize conv_m, FftDirection dir) noexcept;

void bluestein_post_chirp_f64(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale, c64* dst) noexcept;
void bluestein_post_chirp_f32(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale, c32* dst) noexcept;

void bluestein_post_chirp_soa_f64(const f64* u_re, const f64* u_im, usize n,
                                  const f64* chirp_re, const f64* chirp_im,
                                  FftDirection dir, f64 combined_scale,
                                  f64* dst_re, f64* dst_im) noexcept;
void bluestein_post_chirp_soa_f32(const f32* u_re, const f32* u_im, usize n,
                                  const f32* chirp_re, const f32* chirp_im,
                                  FftDirection dir, f32 combined_scale,
                                  f32* dst_re, f32* dst_im) noexcept;

void bluestein_pre_chirp_soa_f64(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                                 const f64* chirp_re, const f64* chirp_im,
                                 FftDirection dir, f64* u_re, f64* u_im) noexcept;
void bluestein_pre_chirp_soa_f32(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                                 const f32* chirp_re, const f32* chirp_im,
                                 FftDirection dir, f32* u_re, f32* u_im) noexcept;

// Half-work RFFT / IRFFT SIMD twist kernels (`n = 2 * half`, `w_re/w_im` holds `exp(-2*pi*i * k / n)` for `k in 0..half/2`).
void rfft_untwist_f64(const f64* z_re, const f64* z_im, usize n,
                      const f64* w_re, const f64* w_im, f64 scale,
                      c64* dst, bool write_conjugate_tail) noexcept;
void rfft_untwist_f32(const f32* z_re, const f32* z_im, usize n,
                      const f32* w_re, const f32* w_im, f32 scale,
                      c32* dst, bool write_conjugate_tail) noexcept;

void irfft_twist_f64(const c64* half_src, usize n,
                     const f64* w_re, const f64* w_im,
                     f64* z_re, f64* z_im) noexcept;
void irfft_twist_f32(const c32* half_src, usize n,
                     const f32* w_re, const f32* w_im,
                     f32* z_re, f32* z_im) noexcept;

} // namespace keel::fft::detail
