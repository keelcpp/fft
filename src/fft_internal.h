#pragma once

#include "keel/fft.h"
#include "keel/math.h"

namespace keel::fft::detail {

inline constexpr usize kMaxFftLen = usize{1} << 30;
inline constexpr usize kMaxStockhamStages = 32;
inline constexpr usize kSixStepMinLen = 24576;
inline constexpr usize kSixStepAnchorBlock = 32;
inline constexpr usize kSixStepFineCount = 9; // indices 0..8 so fine[lanes] == w1^lanes for lanes in {1,2,4,8}
inline constexpr usize kRfftAnchorShift = 6;
inline constexpr usize kRfftAnchorBlock = usize{1} << kRfftAnchorShift; // 64
inline constexpr usize kRfftFineCount = kRfftAnchorBlock + 32;          // 96 (overlap covers up to 32 SIMD lanes)

// Exact mathematical constants for Radix-3, Radix-5, Radix-7, and Radix-8 butterflies
inline constexpr f64 kSqrt2Over2 = 0.707106781186547524400844362104849039;
inline constexpr f64 kSqrt3Over2 = 0.866025403784438646763723170752936183;
inline constexpr f64 kCos2Pi5    = 0.309016994374947424102293417182819059;
inline constexpr f64 kSin2Pi5    = 0.951056516295153572116439333379382143;
inline constexpr f64 kCos4Pi5    = -0.809016994374947424102293417182819059;
inline constexpr f64 kSin4Pi5    = 0.587785252292473129168705954639072768;
inline constexpr f64 kCos2Pi7    = 0.623489801858733530525004884004239820;
inline constexpr f64 kSin2Pi7    = 0.781831482468029808708444526674057750;
inline constexpr f64 kCos4Pi7    = -0.222520933956314404288902564496794759;
inline constexpr f64 kSin4Pi7    = 0.974927912181823607018131682993931217;
inline constexpr f64 kCos6Pi7    = -0.900968867902419126236102319507445051;
inline constexpr f64 kSin6Pi7    = 0.433883739117558120475768332848358755;

// Exact first-quadrant `cos(m * pi / 32)` table (`m = 0..16`) generating all `N = 16, 32, 64` twiddles at compile time
inline constexpr f64 kCosPi32Table[17] = {
    1.0,
    0.995184726672196886244836953109479922,
    0.980785280403230449126182236134239037,
    0.956940335732208864935797886980269969,
    0.923879532511286756128183189396788287,
    0.881921264348354949612915813660416905,
    0.831469612302545237078788377617905757,
    0.773010453362736960810906609758469811,
    0.707106781186547524400844362104849039,
    0.634393284163645498215171613932906450,
    0.555570233019602224742830813948532874,
    0.471396736825997648556387620905285267,
    0.382683432365089771728459984030398867,
    0.290284677254462367636192375896390286,
    0.195090322016128267848284868477022241,
    0.098017140329560601994195563888641846,
    0.0,
};

[[nodiscard]] constexpr f64 root64_re(usize idx) noexcept {
    const usize m = idx & 63;
    if (m <= 16) return kCosPi32Table[m];
    if (m <= 32) return -kCosPi32Table[32 - m];
    if (m <= 48) return -kCosPi32Table[m - 32];
    return kCosPi32Table[64 - m];
}

[[nodiscard]] constexpr f64 root64_im(usize idx) noexcept {
    const usize m = idx & 63;
    if (m == 0 || m == 32) return 0.0;
    if (m <= 16) return -kCosPi32Table[16 - m];
    if (m < 32)  return -kCosPi32Table[m - 16];
    if (m <= 48) return kCosPi32Table[48 - m];
    return kCosPi32Table[m - 48];
}

template <typename T>
struct CodeletTwiddles {
    T tw16_re[3][4]{};
    T tw16_im[3][4]{};
    T tw32_re[3][8]{};
    T tw32_im[3][8]{};
    T tw64_re[7][8]{};
    T tw64_im[7][8]{};

    constexpr CodeletTwiddles() noexcept {
        for (usize p = 1; p < 4; ++p) {
            for (usize k = 0; k < 4; ++k) {
                tw16_re[p - 1][k] = as<T>(root64_re(4 * p * k));
                tw16_im[p - 1][k] = as<T>(root64_im(4 * p * k));
            }
            for (usize k = 0; k < 8; ++k) {
                tw32_re[p - 1][k] = as<T>(root64_re(2 * p * k));
                tw32_im[p - 1][k] = as<T>(root64_im(2 * p * k));
            }
        }
        for (usize p = 1; p < 8; ++p) {
            for (usize k = 0; k < 8; ++k) {
                tw64_re[p - 1][k] = as<T>(root64_re(p * k));
                tw64_im[p - 1][k] = as<T>(root64_im(p * k));
            }
        }
    }
};

template <typename T>
alignas(64) inline constexpr CodeletTwiddles<T> kCodeletTw{};

struct StockhamStage {
    u8 radix = 0;       // 2, 3, 4, 5, 7, or 8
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

// Checks whether `n` factors purely into `{2, 3, 5, 7}` and builds the minimal-pass Stockham stage list:
// - Decomposes `2^c2` into strictly `ceil(c2 / 3)` stages using `{8, 4, 2}`:
//     * `c2 % 3 == 0` -> `8, 8, ..., 8`
//     * `c2 % 3 == 2` -> `4, 8, ..., 8`
//     * `c2 % 3 == 1` -> `2` (when `c2 == 1`) or `4, 4, 8, ..., 8` (when `c2 >= 4`, keeping `l >= 4` SIMD-aligned)
// - Followed by factors of `3`, `5`, and `7` at maximum contiguous `l`.
[[nodiscard]] inline bool is_smooth_2357(usize n) noexcept {
    if (n <= 1) return n == 1;
    while ((n & 1) == 0) n >>= 1;
    while (n % 3 == 0) n /= 3;
    while (n % 5 == 0) n /= 5;
    while (n % 7 == 0) n /= 7;
    return n == 1;
}

[[nodiscard]] inline bool build_stockham_stages(usize n,
                                                StockhamStage (&stages)[kMaxStockhamStages],
                                                usize& stage_count,
                                                usize& total_twiddles,
                                                bool prefer_r8_first = false) noexcept {
    stage_count = 0;
    total_twiddles = 0;
    if (n <= 1) return true;

    usize rem = n;
    usize c2 = 0;
    usize c3 = 0;
    usize c5 = 0;
    usize c7 = 0;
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
    while (rem % 7 == 0) {
        rem /= 7;
        ++c7;
    }
    if (rem != 1) {
        return false;
    }

    u8 radices[kMaxStockhamStages]{};
    usize rcount = 0;

    if (c2 > 0) {
        const usize mod3 = c2 % 3;
        if (mod3 == 0) {
            const usize n8 = c2 / 3;
            for (usize i = 0; i < n8; ++i) radices[rcount++] = 8;
        } else if (mod3 == 2) {
            const usize n8 = c2 / 3;
            if (prefer_r8_first) {
                for (usize i = 0; i < n8; ++i) radices[rcount++] = 8;
                radices[rcount++] = 4;
            } else {
                radices[rcount++] = 4;
                for (usize i = 0; i < n8; ++i) radices[rcount++] = 8;
            }
        } else {
            if (c2 == 1) {
                radices[rcount++] = 2;
            } else if (prefer_r8_first && c2 == 7) {
                radices[rcount++] = 8;
                radices[rcount++] = 8;
                radices[rcount++] = 2;
            } else {
                const usize n8 = (c2 - 4) / 3;
                if (prefer_r8_first) {
                    for (usize i = 0; i < n8; ++i) radices[rcount++] = 8;
                    radices[rcount++] = 4;
                    radices[rcount++] = 4;
                } else {
                    radices[rcount++] = 4;
                    radices[rcount++] = 4;
                    for (usize i = 0; i < n8; ++i) radices[rcount++] = 8;
                }
            }
        }
    }

    for (usize i = 0; i < c3; ++i) radices[rcount++] = 3;
    for (usize i = 0; i < c5; ++i) radices[rcount++] = 5;
    for (usize i = 0; i < c7; ++i) radices[rcount++] = 7;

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

// Smallest `{2, 3, 5, 7}`-smooth number `>= min_len` divisible by 4 (ideal convolution length for Bluestein).
[[nodiscard]] inline usize next_smooth_2357_mul4(usize min_len) noexcept {
    if (min_len <= 4) return 4;
    usize best = Limits<usize>::kMax;
    for (usize p7 = 1; p7 < best; ) {
        for (usize p57 = p7; p57 < best; ) {
            for (usize p357 = p57; p357 < best; ) {
                if (p357 <= Limits<usize>::kMax / 4) {
                    usize cand = p357 * 4;
                    while (cand < min_len && cand <= Limits<usize>::kMax / 2) {
                        cand *= 2;
                    }
                    if (cand >= min_len && cand < best) {
                        best = cand;
                    }
                }
                if (p357 > Limits<usize>::kMax / 3) break;
                p357 *= 3;
            }
            if (p57 > Limits<usize>::kMax / 5) break;
            p57 *= 5;
        }
        if (p7 > Limits<usize>::kMax / 7) break;
        p7 *= 7;
    }
    return best;
}

// Chooses balanced cache-friendly factors `n == n1 * n2` (`16 <= n1 <= n2`) for `{2, 3, 5, 7}`-smooth `n >= kSixStepMinLen`.
// Prefers near-square splits (`n1 / n2` close to 1) with power-of-two multiples (`% 8 == 0` / `% 4 == 0`) on both axes.
[[nodiscard]] inline bool choose_six_step_factors(usize n, usize& out_n1, usize& out_n2) noexcept {
    if (n < kSixStepMinLen || !is_smooth_2357(n)) {
        return false;
    }

    usize rem = n;
    usize c2 = 0, c3 = 0, c5 = 0, c7 = 0;
    while ((rem & 1) == 0) { rem >>= 1; ++c2; }
    while (rem % 3 == 0) { rem /= 3; ++c3; }
    while (rem % 5 == 0) { rem /= 5; ++c5; }
    while (rem % 7 == 0) { rem /= 7; ++c7; }

    usize best_n1 = 0;
    usize best_n2 = 0;
    f64 best_cost = 1.0e100;

    usize v7 = 1;
    for (usize i7 = 0; i7 <= c7; ++i7) {
        usize v5 = v7;
        for (usize i5 = 0; i5 <= c5; ++i5) {
            usize v3 = v5;
            for (usize i3 = 0; i3 <= c3; ++i3) {
                usize d = v3;
                for (usize i2 = 0; i2 <= c2; ++i2) {
                    const usize q = n / d;
                    if (d >= 16 && q >= d) {
                        const f64 ratio = as<f64>(q) / as<f64>(d);
                        f64 align_pen = 1.0;
                        if ((d & 7) == 0 && (q & 7) == 0) {
                            align_pen = 0.70;
                        } else if ((d & 3) == 0 && (q & 3) == 0) {
                            align_pen = 0.82;
                        } else if ((d & 1) == 0 && (q & 1) == 0) {
                            align_pen = 0.92;
                        }
                        if (d == q) {
                            align_pen *= 0.90;
                        }
                        const f64 cost = ratio * align_pen;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_n1 = d;
                            best_n2 = q;
                        }
                    }
                    if (i2 < c2) d <<= 1;
                }
                if (i3 < c3) v3 *= 3;
            }
            if (i5 < c5) v5 *= 5;
        }
        if (i7 < c7) v7 *= 7;
    }

    if (best_n1 == 0 || best_n2 == 0) {
        return false;
    }
    out_n1 = best_n1;
    out_n2 = best_n2;
    return true;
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
// Backend Dispatch Entry Points (Overloaded for `f64` and `f32`)
// ============================================================================

void fft_small_codelet(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept;
void fft_small_codelet(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept;

void stockham_exec_aos(const c64* src, c64* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_base, usize skew_stride,
                       FftDirection dir, f64 scale) noexcept;
void stockham_exec_aos(const c32* src, c32* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_base, usize skew_stride,
                       FftDirection dir, f32 scale) noexcept;

void stockham_exec_aos_to_soa(const c64* src, f64* dst_re, f64* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir) noexcept;
void stockham_exec_aos_to_soa(const c32* src, f32* dst_re, f32* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir) noexcept;

void stockham_exec_soa_to_aos(f64* src_re, f64* src_im, c64* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir, f64 scale) noexcept;
void stockham_exec_soa_to_aos(f32* src_re, f32* src_im, c32* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir, f32 scale) noexcept;

void stockham_exec_soa(f64* io_re, f64* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_tmp_re, f64* scratch_tmp_im,
                       FftDirection dir) noexcept;
void stockham_exec_soa(f32* io_re, f32* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_tmp_re, f32* scratch_tmp_im,
                       FftDirection dir) noexcept;

void bluestein_pre_chirp(const c64* src, usize src_len, usize conv_m,
                         const f64* chirp_re, const f64* chirp_im,
                         FftDirection dir, f64* u_re, f64* u_im) noexcept;
void bluestein_pre_chirp(const c32* src, usize src_len, usize conv_m,
                         const f32* chirp_re, const f32* chirp_im,
                         FftDirection dir, f32* u_re, f32* u_im) noexcept;

void bluestein_pre_chirp_soa(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept;
void bluestein_pre_chirp_soa(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept;

void bluestein_pointwise_mul(f64* u_re, f64* u_im,
                             const f64* vf_re, const f64* vf_im,
                             usize conv_m, FftDirection dir) noexcept;
void bluestein_pointwise_mul(f32* u_re, f32* u_im,
                             const f32* vf_re, const f32* vf_im,
                             usize conv_m, FftDirection dir) noexcept;

void bluestein_post_chirp(const f64* u_re, const f64* u_im, usize n,
                          const f64* chirp_re, const f64* chirp_im,
                          FftDirection dir, f64 combined_scale, c64* dst) noexcept;
void bluestein_post_chirp(const f32* u_re, const f32* u_im, usize n,
                          const f32* chirp_re, const f32* chirp_im,
                          FftDirection dir, f32 combined_scale, c32* dst) noexcept;

void bluestein_post_chirp_soa(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale,
                              f64* dst_re, f64* dst_im) noexcept;
void bluestein_post_chirp_soa(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale,
                              f32* dst_re, f32* dst_im) noexcept;

void rfft_untwist(const f64* z_re, const f64* z_im, usize n,
                  const f64* anchor_re, const f64* anchor_im,
                  const f64* fine_re, const f64* fine_im, f64 scale,
                  c64* dst, bool write_conjugate_tail) noexcept;
void rfft_untwist(const f32* z_re, const f32* z_im, usize n,
                  const f32* anchor_re, const f32* anchor_im,
                  const f32* fine_re, const f32* fine_im, f32 scale,
                  c32* dst, bool write_conjugate_tail) noexcept;

void irfft_twist(const c64* half_src, usize n,
                 const f64* anchor_re, const f64* anchor_im,
                 const f64* fine_re, const f64* fine_im,
                 f64* z_re, f64* z_im) noexcept;
void irfft_twist(const c32* half_src, usize n,
                 const f32* anchor_re, const f32* anchor_im,
                 const f32* fine_re, const f32* fine_im,
                 f32* z_re, f32* z_im) noexcept;

// Range-sliced AoS RFFT untwist & IRFFT twist (`pair_beg .. pair_end` in `[0, (n/2 - 1)/2 + 1]`)
// Enables zero-copy parallel untwist/twist directly on Six-Step AoS complex buffers.
void rfft_untwist_aos_range(const c64* z, usize n,
                            const f64* anchor_re, const f64* anchor_im,
                            const f64* fine_re, const f64* fine_im, f64 scale,
                            c64* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept;
void rfft_untwist_aos_range(const c32* z, usize n,
                            const f32* anchor_re, const f32* anchor_im,
                            const f32* fine_re, const f32* fine_im, f32 scale,
                            c32* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept;

void irfft_twist_aos_range(const c64* half_src, usize n,
                           const f64* anchor_re, const f64* anchor_im,
                           const f64* fine_re, const f64* fine_im,
                           c64* z, usize pair_beg, usize pair_end) noexcept;
void irfft_twist_aos_range(const c32* half_src, usize n,
                           const f32* anchor_re, const f32* anchor_im,
                           const f32* fine_re, const f32* fine_im,
                           c32* z, usize pair_beg, usize pair_end) noexcept;

// SIMD-accelerated cache-blocked 2-D matrix/panel transpose (`[rows x cols]` -> `[cols x rows]`).
void transpose_complex(const c64* src, usize src_ld,
                       c64* dst, usize dst_ld,
                       usize rows, usize cols) noexcept;
void transpose_complex(const c32* src, usize src_ld,
                       c32* dst, usize dst_ld,
                       usize rows, usize cols) noexcept;

void transpose_real(const f64* src, usize src_ld,
                    f64* dst, usize dst_ld,
                    usize rows, usize cols) noexcept;
void transpose_real(const f32* src, usize src_ld,
                    f32* dst, usize dst_ld,
                    usize rows, usize cols) noexcept;

void transpose_square_inplace(f64* data, usize n) noexcept;
void transpose_square_inplace(f32* data, usize n) noexcept;
void transpose_square_inplace(c64* data, usize n) noexcept;
void transpose_square_inplace(c32* data, usize n) noexcept;

// Fused Six-Step Phase-1 row twiddle multiply (`dst[k1] = src[k1] * exp(sign * 2*pi*i * n2 * k1 / N)`).
void six_step_twiddle_mul_store(const c64* src, c64* dst, usize n1,
                                const f64* anchor_re, const f64* anchor_im,
                                const f64* fine_re, const f64* fine_im,
                                FftDirection dir) noexcept;
void six_step_twiddle_mul_store(const c32* src, c32* dst, usize n1,
                                const f32* anchor_re, const f32* anchor_im,
                                const f32* fine_re, const f32* fine_im,
                                FftDirection dir) noexcept;

// ============================================================================
// Shared Internal Scheduling, Tiling, Twiddle & Plan-Cache Helpers
// ============================================================================

inline constexpr usize kMaxCachedFftLen = usize{1} << 22; // 4,194,304
inline constexpr usize kMinParallelOpsF64 = 96 * 1024;
inline constexpr usize kMinParallelOpsF32 = 160 * 1024;

template <typename T>
[[nodiscard]] constexpr usize min_parallel_ops() noexcept {
    return IsSame<T, f64> ? kMinParallelOpsF64 : kMinParallelOpsF32;
}

inline void split_range(usize total, u32 tid, u32 nthreads, usize& beg, usize& end) noexcept {
    if (nthreads == 0u || tid >= nthreads || total == 0) {
        beg = 0;
        end = 0;
        return;
    }
    const usize p = as<usize>(nthreads);
    const usize i = as<usize>(tid);
    const usize base = total / p;
    const usize rem = total % p;
    beg = i * base + ((i < rem) ? i : rem);
    end = beg + base + ((i < rem) ? usize{1} : usize{0});
}

[[nodiscard]] u32 effective_fft_threads(usize work_units, usize min_units_per_thread,
                                        bool allow_threads, u32 max_cap = 0u) noexcept;

[[nodiscard]] inline usize approx_fft_ops(usize count_1d, usize len) noexcept {
    if (count_1d == 0 || len <= 1) return 0;
    usize lg = 1;
    usize v = len;
    while (v > 2) {
        v >>= 1;
        ++lg;
    }
    return sat_mul(count_1d, sat_mul(len, lg));
}

[[nodiscard]] constexpr usize padded_2d_stride(usize len) noexcept {
    return ((len & 31) == 0 && len >= 64) ? (len + 4) : len;
}

template <typename T>
[[nodiscard]] constexpr usize min_panel_width() noexcept {
    return 64 / sizeof(Complex<T>);
}

template <typename T>
[[nodiscard]] constexpr usize choose_panel_width(usize col_len, usize total_cols = 0,
                                                 u32 nthreads = 1u) noexcept {
    constexpr usize kMinCacheLineCols = min_panel_width<T>();
    constexpr usize kMaxCols = IsSame<T, f64> ? usize{16} : usize{32};
    constexpr usize kTargetBytes = 256 * 1024;
    usize b = kMinCacheLineCols;
    if (col_len > 0) {
        const usize row_bytes = col_len * sizeof(Complex<T>);
        const usize raw = kTargetBytes / (row_bytes > 0 ? row_bytes : 1);
        if (raw >= kMaxCols) {
            b = kMaxCols;
        } else if (raw >= 16) {
            b = 16;
        } else if (raw >= 8) {
            b = 8;
        }
    }
    if (nthreads > 1u && total_cols > 0) {
        const usize target_panels = as<usize>(nthreads) * 4;
        while (b > kMinCacheLineCols && total_cols < target_panels * b) {
            b >>= 1;
        }
        if (b < kMinCacheLineCols) b = kMinCacheLineCols;
    }
    return b;
}

[[nodiscard]] inline bool byte_ranges_overlap(const void* a, usize a_bytes,
                                              const void* b, usize b_bytes) noexcept {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const auto* a_beg = static_cast<const u8*>(a);
    const auto* b_beg = static_cast<const u8*>(b);
    return (a_beg < b_beg + b_bytes) && (b_beg < a_beg + a_bytes);
}

[[nodiscard]] Allocator* plan_cache_allocator() noexcept;

void populate_linear_twiddles_f64(f64* wr, f64* wi, usize len, f64 step_angle) noexcept;
void populate_linear_twiddles_f32(f32* wr, f32* wi, usize len, f64 step_angle) noexcept;

template <typename T>
inline void populate_linear_twiddles(T* wr, T* wi, usize len, f64 step_angle) noexcept {
    if constexpr (IsSame<T, f64>) {
        populate_linear_twiddles_f64(wr, wi, len, step_angle);
    } else {
        populate_linear_twiddles_f32(wr, wi, len, step_angle);
    }
}

template <typename T>
struct PlanHolder {
    FftPlan1DT<T> owned{};
    const FftPlan1DT<T>* ptr = nullptr;
};

[[nodiscard]] Result<PlanHolder<f64>> acquire_plan_1d_f64(usize n);
[[nodiscard]] Result<PlanHolder<f32>> acquire_plan_1d_f32(usize n);

template <typename T>
[[nodiscard]] inline Result<PlanHolder<T>> acquire_plan(usize n) {
    if constexpr (IsSame<T, f64>) {
        return acquire_plan_1d_f64(n);
    } else {
        return acquire_plan_1d_f32(n);
    }
}

} // namespace keel::fft::detail
