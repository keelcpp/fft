// Standalone Highway SIMD TU for symmetric half-work RFFT/IRFFT twists and vectorized Bluestein kernels.

#include "fft_portable_impl.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fft_twist_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::fft::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ============================================================================
// Half-Work RFFT Untwist & IRFFT Twist (Computes `k` and `half - k` Together)
// ============================================================================

template <class D, typename T = hn::TFromD<D>, class V = hn::Vec<D>>
HWY_INLINE void load_rfft_twiddle_vec(D d, usize k,
                                      const T* anchor_re, const T* anchor_im,
                                      const T* fine_re, const T* fine_im,
                                      V& wr, V& wi) noexcept {
    const usize q = k >> kRfftAnchorShift;
    const usize r = k & (kRfftAnchorBlock - 1);
    const V ar = hn::Set(d, anchor_re[q]);
    const V ai = hn::Set(d, anchor_im[q]);
    const V fr = hn::LoadU(d, fine_re + r);
    const V fi = hn::LoadU(d, fine_im + r);
    wr = hn::NegMulAdd(ai, fi, hn::Mul(ar, fr));
    wi = hn::MulAdd(ar, fi, hn::Mul(ai, fr));
}

template <typename T>
HWY_INLINE void load_rfft_twiddle_scalar(usize k,
                                         const T* anchor_re, const T* anchor_im,
                                         const T* fine_re, const T* fine_im,
                                         T& wr, T& wi) noexcept {
    const usize q = k >> kRfftAnchorShift;
    const usize r = k & (kRfftAnchorBlock - 1);
    const T ar = anchor_re[q], ai = anchor_im[q];
    const T fr = fine_re[r], fi = fine_im[r];
    wr = ar * fr - ai * fi;
    wi = ar * fi + ai * fr;
}

template <typename T, bool WriteConjugateTail>
void hwy_rfft_untwist_body(const T* z_re, const T* z_im, usize n,
                           const T* anchor_re, const T* anchor_im,
                           const T* fine_re, const T* fine_im, T scale,
                           Complex<T>* dst) noexcept {
    const usize half = n >> 1;
    const T z0r = z_re[0];
    const T z0i = z_im[0];
    dst[0] = Complex<T>((z0r + z0i) * scale, T(0));
    dst[half] = Complex<T>((z0r - z0i) * scale, T(0));
    if (half <= 1) return;

    const hn::CappedTag<T, 32> d;
    const usize lanes = hn::Lanes(d);
    const T hs = T(0.5) * scale;
    const auto v_hs = hn::Set(d, hs);

    usize k = 1;
    for (; 2 * (k + lanes) <= half + 1; k += lanes) {
        const usize m_start = half - k - lanes + 1;
        const auto zkr = hn::LoadU(d, z_re + k);
        const auto zki = hn::LoadU(d, z_im + k);
        const auto zmr = hn::Reverse(d, hn::LoadU(d, z_re + m_start));
        const auto zmi = hn::Reverse(d, hn::LoadU(d, z_im + m_start));

        const auto er = hn::Mul(v_hs, hn::Add(zkr, zmr));
        const auto ei = hn::Mul(v_hs, hn::Sub(zki, zmi));
        const auto o_re = hn::Mul(v_hs, hn::Add(zki, zmi));
        const auto o_im = hn::Mul(v_hs, hn::Sub(zmr, zkr));

        hn::Vec<decltype(d)> wr, wi;
        load_rfft_twiddle_vec(d, k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const auto wor = hn::NegMulAdd(wi, o_im, hn::Mul(wr, o_re));
        const auto woi = hn::MulAdd(wi, o_re, hn::Mul(wr, o_im));

        const auto xkr = hn::Add(er, wor);
        const auto xki = hn::Add(ei, woi);
        const auto xmr = hn::Sub(er, wor);
        const auto xmi = hn::Sub(woi, ei);

        hn::StoreInterleaved2(xkr, xki, d, reinterpret_cast<T*>(dst + k));
        hn::StoreInterleaved2(hn::Reverse(d, xmr), hn::Reverse(d, xmi), d, reinterpret_cast<T*>(dst + m_start));

        if constexpr (WriteConjugateTail) {
            hn::StoreInterleaved2(hn::Reverse(d, xkr), hn::Neg(hn::Reverse(d, xki)),
                                  d, reinterpret_cast<T*>(dst + (n - k - lanes + 1)));
            hn::StoreInterleaved2(xmr, hn::Neg(xmi), d, reinterpret_cast<T*>(dst + (half + k)));
        }
    }

    const usize pairs = (half - 1) >> 1;
    for (; k <= pairs; ++k) {
        const usize m = half - k;
        const T zkr = z_re[k], zki = z_im[k];
        const T zmr = z_re[m], zmi = z_im[m];

        const T er = hs * (zkr + zmr);
        const T ei = hs * (zki - zmi);
        const T o_re = hs * (zki + zmi);
        const T o_im = hs * (zmr - zkr);

        T wr, wi;
        load_rfft_twiddle_scalar(k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const T wor = wr * o_re - wi * o_im;
        const T woi = wr * o_im + wi * o_re;

        const Complex<T> xk(er + wor, ei + woi);
        const Complex<T> xm(er - wor, woi - ei);
        dst[k] = xk;
        dst[m] = xm;
        if constexpr (WriteConjugateTail) {
            dst[n - k] = conj(xk);
            dst[n - m] = conj(xm);
        }
    }
    if ((half & 1) == 0) {
        const usize mid = half >> 1;
        const Complex<T> xmid(z_re[mid] * scale, -z_im[mid] * scale);
        dst[mid] = xmid;
        if constexpr (WriteConjugateTail) {
            dst[n - mid] = conj(xmid);
        }
    }
}

template <typename T>
void hwy_irfft_twist_body(const Complex<T>* half_src, usize n,
                          const T* anchor_re, const T* anchor_im,
                          const T* fine_re, const T* fine_im,
                          T* z_re, T* z_im) noexcept {
    const usize half = n >> 1;
    const T x0 = half_src[0].re;
    const T xh = half_src[half].re;
    z_re[0] = T(0.5) * (x0 + xh);
    z_im[0] = T(0.5) * (x0 - xh);
    if (half <= 1) return;

    const hn::CappedTag<T, 32> d;
    const usize lanes = hn::Lanes(d);
    const auto v_half = hn::Set(d, T(0.5));

    usize k = 1;
    for (; 2 * (k + lanes) <= half + 1; k += lanes) {
        const usize m_start = half - k - lanes + 1;
        hn::Vec<decltype(d)> xkr, xki, xmr_raw, xmi_raw;
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(half_src + k), xkr, xki);
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(half_src + m_start), xmr_raw, xmi_raw);
        const auto xmr = hn::Reverse(d, xmr_raw);
        const auto xmi = hn::Reverse(d, xmi_raw);

        const auto er = hn::Mul(v_half, hn::Add(xkr, xmr));
        const auto ei = hn::Mul(v_half, hn::Sub(xki, xmi));
        const auto ur = hn::Mul(v_half, hn::Sub(xkr, xmr));
        const auto ui = hn::Mul(v_half, hn::Add(xki, xmi));

        hn::Vec<decltype(d)> wr, wi;
        load_rfft_twiddle_vec(d, k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const auto qr = hn::NegMulAdd(wr, ui, hn::Mul(wi, ur));
        const auto qi = hn::MulAdd(wr, ur, hn::Mul(wi, ui));

        hn::StoreU(hn::Add(er, qr), d, z_re + k);
        hn::StoreU(hn::Add(ei, qi), d, z_im + k);
        hn::StoreU(hn::Reverse(d, hn::Sub(er, qr)), d, z_re + m_start);
        hn::StoreU(hn::Reverse(d, hn::Sub(qi, ei)), d, z_im + m_start);
    }

    const usize pairs = (half - 1) >> 1;
    for (; k <= pairs; ++k) {
        const usize m = half - k;
        const T xkr = half_src[k].re, xki = half_src[k].im;
        const T xmr = half_src[m].re, xmi = half_src[m].im;

        const T er = T(0.5) * (xkr + xmr);
        const T ei = T(0.5) * (xki - xmi);
        const T ur = T(0.5) * (xkr - xmr);
        const T ui = T(0.5) * (xki + xmi);

        T wr, wi;
        load_rfft_twiddle_scalar(k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const T qr = wi * ur - wr * ui;
        const T qi = wr * ur + wi * ui;

        z_re[k] = er + qr;
        z_im[k] = ei + qi;
        z_re[m] = er - qr;
        z_im[m] = qi - ei;
    }
    if ((half & 1) == 0) {
        const usize mid = half >> 1;
        z_re[mid] = half_src[mid].re;
        z_im[mid] = -half_src[mid].im;
    }
}

template <typename T, bool WriteConjugateTail>
void hwy_rfft_untwist_aos_range_body(const Complex<T>* z, usize n,
                                     const T* anchor_re, const T* anchor_im,
                                     const T* fine_re, const T* fine_im, T scale,
                                     Complex<T>* dst, usize pair_beg, usize pair_end) noexcept {
    const usize half = n >> 1;
    const usize pairs = (half > 1) ? ((half - 1) >> 1) : 0;
    if (pair_beg == 0) {
        const T z0r = z[0].re;
        const T z0i = z[0].im;
        dst[0] = Complex<T>((z0r + z0i) * scale, T(0));
        dst[half] = Complex<T>((z0r - z0i) * scale, T(0));
    }
    if (half <= 1) return;

    const hn::CappedTag<T, 32> d;
    const usize lanes = hn::Lanes(d);
    const T hs = T(0.5) * scale;
    const auto v_hs = hn::Set(d, hs);

    usize k = (pair_beg < 1) ? usize{1} : pair_beg;
    const usize k_hi = (pair_end > pairs + 1) ? (pairs + 1) : pair_end;

    for (; k + lanes <= k_hi; k += lanes) {
        const usize m_start = half - k - lanes + 1;
        hn::Vec<decltype(d)> zkr, zki, zmr_raw, zmi_raw;
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(z + k), zkr, zki);
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(z + m_start), zmr_raw, zmi_raw);
        const auto zmr = hn::Reverse(d, zmr_raw);
        const auto zmi = hn::Reverse(d, zmi_raw);

        const auto er = hn::Mul(v_hs, hn::Add(zkr, zmr));
        const auto ei = hn::Mul(v_hs, hn::Sub(zki, zmi));
        const auto o_re = hn::Mul(v_hs, hn::Add(zki, zmi));
        const auto o_im = hn::Mul(v_hs, hn::Sub(zmr, zkr));

        hn::Vec<decltype(d)> wr, wi;
        load_rfft_twiddle_vec(d, k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const auto wor = hn::NegMulAdd(wi, o_im, hn::Mul(wr, o_re));
        const auto woi = hn::MulAdd(wi, o_re, hn::Mul(wr, o_im));

        const auto xkr = hn::Add(er, wor);
        const auto xki = hn::Add(ei, woi);
        const auto xmr = hn::Sub(er, wor);
        const auto xmi = hn::Sub(woi, ei);

        hn::StoreInterleaved2(xkr, xki, d, reinterpret_cast<T*>(dst + k));
        hn::StoreInterleaved2(hn::Reverse(d, xmr), hn::Reverse(d, xmi), d, reinterpret_cast<T*>(dst + m_start));

        if constexpr (WriteConjugateTail) {
            hn::StoreInterleaved2(hn::Reverse(d, xkr), hn::Neg(hn::Reverse(d, xki)),
                                  d, reinterpret_cast<T*>(dst + (n - k - lanes + 1)));
            hn::StoreInterleaved2(xmr, hn::Neg(xmi), d, reinterpret_cast<T*>(dst + (half + k)));
        }
    }

    for (; k < k_hi; ++k) {
        const usize m = half - k;
        const T zkr = z[k].re, zki = z[k].im;
        const T zmr = z[m].re, zmi = z[m].im;

        const T er = hs * (zkr + zmr);
        const T ei = hs * (zki - zmi);
        const T o_re = hs * (zki + zmi);
        const T o_im = hs * (zmr - zkr);

        T wr, wi;
        load_rfft_twiddle_scalar(k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const T wor = wr * o_re - wi * o_im;
        const T woi = wr * o_im + wi * o_re;

        const Complex<T> xk(er + wor, ei + woi);
        const Complex<T> xm(er - wor, woi - ei);
        dst[k] = xk;
        dst[m] = xm;
        if constexpr (WriteConjugateTail) {
            dst[n - k] = conj(xk);
            dst[n - m] = conj(xm);
        }
    }

    if ((half & 1) == 0 && pair_end > pairs) {
        const usize mid = half >> 1;
        const Complex<T> xmid(z[mid].re * scale, -z[mid].im * scale);
        dst[mid] = xmid;
        if constexpr (WriteConjugateTail) {
            dst[n - mid] = conj(xmid);
        }
    }
}

template <typename T>
void hwy_irfft_twist_aos_range_body(const Complex<T>* half_src, usize n,
                                    const T* anchor_re, const T* anchor_im,
                                    const T* fine_re, const T* fine_im,
                                    Complex<T>* z, usize pair_beg, usize pair_end) noexcept {
    const usize half = n >> 1;
    const usize pairs = (half > 1) ? ((half - 1) >> 1) : 0;
    if (pair_beg == 0) {
        const T x0 = half_src[0].re;
        const T xh = half_src[half].re;
        z[0] = Complex<T>(T(0.5) * (x0 + xh), T(0.5) * (x0 - xh));
    }
    if (half <= 1) return;

    const hn::CappedTag<T, 32> d;
    const usize lanes = hn::Lanes(d);
    const auto v_half = hn::Set(d, T(0.5));

    usize k = (pair_beg < 1) ? usize{1} : pair_beg;
    const usize k_hi = (pair_end > pairs + 1) ? (pairs + 1) : pair_end;

    for (; k + lanes <= k_hi; k += lanes) {
        const usize m_start = half - k - lanes + 1;
        hn::Vec<decltype(d)> xkr, xki, xmr_raw, xmi_raw;
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(half_src + k), xkr, xki);
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(half_src + m_start), xmr_raw, xmi_raw);
        const auto xmr = hn::Reverse(d, xmr_raw);
        const auto xmi = hn::Reverse(d, xmi_raw);

        const auto er = hn::Mul(v_half, hn::Add(xkr, xmr));
        const auto ei = hn::Mul(v_half, hn::Sub(xki, xmi));
        const auto ur = hn::Mul(v_half, hn::Sub(xkr, xmr));
        const auto ui = hn::Mul(v_half, hn::Add(xki, xmi));

        hn::Vec<decltype(d)> wr, wi;
        load_rfft_twiddle_vec(d, k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const auto qr = hn::NegMulAdd(wr, ui, hn::Mul(wi, ur));
        const auto qi = hn::MulAdd(wr, ur, hn::Mul(wi, ui));

        hn::StoreInterleaved2(hn::Add(er, qr), hn::Add(ei, qi), d, reinterpret_cast<T*>(z + k));
        hn::StoreInterleaved2(hn::Reverse(d, hn::Sub(er, qr)), hn::Reverse(d, hn::Sub(qi, ei)),
                              d, reinterpret_cast<T*>(z + m_start));
    }

    for (; k < k_hi; ++k) {
        const usize m = half - k;
        const T xkr = half_src[k].re, xki = half_src[k].im;
        const T xmr = half_src[m].re, xmi = half_src[m].im;

        const T er = T(0.5) * (xkr + xmr);
        const T ei = T(0.5) * (xki - xmi);
        const T ur = T(0.5) * (xkr - xmr);
        const T ui = T(0.5) * (xki + xmi);

        T wr, wi;
        load_rfft_twiddle_scalar(k, anchor_re, anchor_im, fine_re, fine_im, wr, wi);
        const T qr = wi * ur - wr * ui;
        const T qi = wr * ur + wi * ui;

        z[k] = Complex<T>(er + qr, ei + qi);
        z[m] = Complex<T>(er - qr, qi - ei);
    }

    if ((half & 1) == 0 && pair_end > pairs) {
        const usize mid = half >> 1;
        z[mid] = Complex<T>(half_src[mid].re, -half_src[mid].im);
    }
}

// ============================================================================
// SIMD Blocked Complex Matrix Transpose & Six-Step Fused Twiddle Multiply
// ============================================================================

void hwy_transpose_c64(const c64* src, usize src_ld,
                       c64* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
#if HWY_CAP_GE256
    const hn::FixedTag<f64, 4> d4;
    constexpr usize kMacro = 32;
    constexpr usize kTile = 4;
    const usize r_body = rows & ~(kTile - 1);
    const usize c_body = cols & ~(kTile - 1);

    for (usize rb = 0; rb < r_body; rb += kMacro) {
        const usize r_lim = (rb + kMacro < r_body) ? (rb + kMacro) : r_body;
        for (usize cb = 0; cb < c_body; cb += kMacro) {
            const usize c_lim = (cb + kMacro < c_body) ? (cb + kMacro) : c_body;
            for (usize r0 = rb; r0 < r_lim; r0 += kTile) {
                const f64* sr0 = reinterpret_cast<const f64*>(src + (r0 + 0) * src_ld);
                const f64* sr1 = reinterpret_cast<const f64*>(src + (r0 + 1) * src_ld);
                const f64* sr2 = reinterpret_cast<const f64*>(src + (r0 + 2) * src_ld);
                const f64* sr3 = reinterpret_cast<const f64*>(src + (r0 + 3) * src_ld);
                for (usize c0 = cb; c0 < c_lim; c0 += kTile) {
                    const usize sc = c0 * 2;
                    const auto a0 = hn::LoadU(d4, sr0 + sc);
                    const auto b0 = hn::LoadU(d4, sr0 + sc + 4);
                    const auto a1 = hn::LoadU(d4, sr1 + sc);
                    const auto b1 = hn::LoadU(d4, sr1 + sc + 4);
                    const auto a2 = hn::LoadU(d4, sr2 + sc);
                    const auto b2 = hn::LoadU(d4, sr2 + sc + 4);
                    const auto a3 = hn::LoadU(d4, sr3 + sc);
                    const auto b3 = hn::LoadU(d4, sr3 + sc + 4);

                    f64* dc0 = reinterpret_cast<f64*>(dst + (c0 + 0) * dst_ld + r0);
                    f64* dc1 = reinterpret_cast<f64*>(dst + (c0 + 1) * dst_ld + r0);
                    f64* dc2 = reinterpret_cast<f64*>(dst + (c0 + 2) * dst_ld + r0);
                    f64* dc3 = reinterpret_cast<f64*>(dst + (c0 + 3) * dst_ld + r0);

                    hn::StoreU(hn::ConcatLowerLower(d4, a1, a0), d4, dc0);
                    hn::StoreU(hn::ConcatLowerLower(d4, a3, a2), d4, dc0 + 4);
                    hn::StoreU(hn::ConcatUpperUpper(d4, a1, a0), d4, dc1);
                    hn::StoreU(hn::ConcatUpperUpper(d4, a3, a2), d4, dc1 + 4);
                    hn::StoreU(hn::ConcatLowerLower(d4, b1, b0), d4, dc2);
                    hn::StoreU(hn::ConcatLowerLower(d4, b3, b2), d4, dc2 + 4);
                    hn::StoreU(hn::ConcatUpperUpper(d4, b1, b0), d4, dc3);
                    hn::StoreU(hn::ConcatUpperUpper(d4, b3, b2), d4, dc3 + 4);
                }
            }
        }
        if (c_body < cols) {
            for (usize r = rb; r < r_lim; ++r) {
                const c64* s_row = src + r * src_ld;
                for (usize c = c_body; c < cols; ++c) {
                    dst[c * dst_ld + r] = s_row[c];
                }
            }
        }
    }
    if (r_body < rows) {
        for (usize r = r_body; r < rows; ++r) {
            const c64* s_row = src + r * src_ld;
            for (usize c = 0; c < cols; ++c) {
                dst[c * dst_ld + r] = s_row[c];
            }
        }
    }
#else
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
#endif
}

void hwy_transpose_c32(const c32* src, usize src_ld,
                       c32* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
#if HWY_CAP_GE256
    const hn::FixedTag<u64, 4> d4;
    constexpr usize kMacro = 32;
    constexpr usize kTile = 4;
    const usize r_body = rows & ~(kTile - 1);
    const usize c_body = cols & ~(kTile - 1);

    for (usize rb = 0; rb < r_body; rb += kMacro) {
        const usize r_lim = (rb + kMacro < r_body) ? (rb + kMacro) : r_body;
        for (usize cb = 0; cb < c_body; cb += kMacro) {
            const usize c_lim = (cb + kMacro < c_body) ? (cb + kMacro) : c_body;
            for (usize r0 = rb; r0 < r_lim; r0 += kTile) {
                const u64* sr0 = reinterpret_cast<const u64*>(src + (r0 + 0) * src_ld);
                const u64* sr1 = reinterpret_cast<const u64*>(src + (r0 + 1) * src_ld);
                const u64* sr2 = reinterpret_cast<const u64*>(src + (r0 + 2) * src_ld);
                const u64* sr3 = reinterpret_cast<const u64*>(src + (r0 + 3) * src_ld);
                for (usize c0 = cb; c0 < c_lim; c0 += kTile) {
                    const auto v0 = hn::LoadU(d4, sr0 + c0);
                    const auto v1 = hn::LoadU(d4, sr1 + c0);
                    const auto v2 = hn::LoadU(d4, sr2 + c0);
                    const auto v3 = hn::LoadU(d4, sr3 + c0);

                    const auto t0 = hn::InterleaveLower(d4, v0, v1);
                    const auto t1 = hn::InterleaveUpper(d4, v0, v1);
                    const auto t2 = hn::InterleaveLower(d4, v2, v3);
                    const auto t3 = hn::InterleaveUpper(d4, v2, v3);

                    hn::StoreU(hn::ConcatLowerLower(d4, t2, t0), d4, reinterpret_cast<u64*>(dst + (c0 + 0) * dst_ld + r0));
                    hn::StoreU(hn::ConcatLowerLower(d4, t3, t1), d4, reinterpret_cast<u64*>(dst + (c0 + 1) * dst_ld + r0));
                    hn::StoreU(hn::ConcatUpperUpper(d4, t2, t0), d4, reinterpret_cast<u64*>(dst + (c0 + 2) * dst_ld + r0));
                    hn::StoreU(hn::ConcatUpperUpper(d4, t3, t1), d4, reinterpret_cast<u64*>(dst + (c0 + 3) * dst_ld + r0));
                }
            }
        }
        if (c_body < cols) {
            for (usize r = rb; r < r_lim; ++r) {
                const c32* s_row = src + r * src_ld;
                for (usize c = c_body; c < cols; ++c) {
                    dst[c * dst_ld + r] = s_row[c];
                }
            }
        }
    }
    if (r_body < rows) {
        for (usize r = r_body; r < rows; ++r) {
            const c32* s_row = src + r * src_ld;
            for (usize c = 0; c < cols; ++c) {
                dst[c * dst_ld + r] = s_row[c];
            }
        }
    }
#else
    portable::transpose_complex_portable(src, src_ld, dst, dst_ld, rows, cols);
#endif
}

template <typename T, bool Inverse>
void hwy_six_step_twiddle_mul_store_dir(const Complex<T>* src, Complex<T>* dst, usize n1,
                                        const T* anchor_re, const T* anchor_im,
                                        const T* fine_re, const T* fine_im) noexcept {
    constexpr usize kBlk = kSixStepAnchorBlock;
    const hn::CappedTag<T, 8> d;
    const usize lanes = hn::Lanes(d);

    const auto fr = hn::LoadU(d, fine_re);
    const auto fi = hn::LoadU(d, fine_im);
    const auto step_r = hn::Set(d, fine_re[lanes]);
    const auto step_i = hn::Set(d, fine_im[lanes]);
    const T s1_r = fine_re[1];
    const T s1_i = fine_im[1];

    usize q = 0;
    for (usize k0 = 0; k0 < n1; k0 += kBlk, ++q) {
        const usize lim = (k0 + kBlk <= n1) ? (k0 + kBlk) : n1;
        const auto ar = hn::Set(d, anchor_re[q]);
        const auto ai = hn::Set(d, anchor_im[q]);
        auto wr = hn::NegMulAdd(ai, fi, hn::Mul(ar, fr));
        auto wi = hn::MulAdd(ar, fi, hn::Mul(ai, fr));

        usize k = k0;
        for (; k + lanes <= lim; k += lanes) {
            hn::Vec<decltype(d)> xr, xi;
            hn::LoadInterleaved2(d, reinterpret_cast<const T*>(src + k), xr, xi);
            hn::Vec<decltype(d)> yr, yi;
            if constexpr (!Inverse) {
                yr = hn::NegMulAdd(xi, wi, hn::Mul(xr, wr));
                yi = hn::MulAdd(xr, wi, hn::Mul(xi, wr));
            } else {
                yr = hn::MulAdd(xi, wi, hn::Mul(xr, wr));
                yi = hn::NegMulAdd(xr, wi, hn::Mul(xi, wr));
            }
            hn::StoreInterleaved2(yr, yi, d, reinterpret_cast<T*>(dst + k));

            const auto nwr = hn::NegMulAdd(wi, step_i, hn::Mul(wr, step_r));
            const auto nwi = hn::MulAdd(wr, step_i, hn::Mul(wi, step_r));
            wr = nwr;
            wi = nwi;
        }
        if (k < lim) {
            T cwr = hn::GetLane(wr);
            T cwi = hn::GetLane(wi);
            for (; k < lim; ++k) {
                const T xr = src[k].re;
                const T xi = src[k].im;
                if constexpr (!Inverse) {
                    dst[k] = Complex<T>(xr * cwr - xi * cwi, xr * cwi + xi * cwr);
                } else {
                    dst[k] = Complex<T>(xr * cwr + xi * cwi, xi * cwr - xr * cwi);
                }
                const T nwr = cwr * s1_r - cwi * s1_i;
                const T nwi = cwr * s1_i + cwi * s1_r;
                cwr = nwr;
                cwi = nwi;
            }
        }
    }
}

// ============================================================================
// Vectorized Bluestein Pre-Chirp, Pointwise Multiply, and Post-Chirp
// ============================================================================

template <typename T, bool Inverse>
void hwy_bluestein_pre_chirp_dir(const Complex<T>* src, usize src_len, usize conv_m,
                                 const T* chirp_re, const T* chirp_im,
                                 T* u_re, T* u_im) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize k = 0;
    for (; k + lanes <= src_len; k += lanes) {
        hn::Vec<decltype(d)> xr, xi;
        hn::LoadInterleaved2(d, reinterpret_cast<const T*>(src + k), xr, xi);
        const auto cr = hn::LoadU(d, chirp_re + k);
        const auto ci = hn::LoadU(d, chirp_im + k);
        if constexpr (!Inverse) {
            hn::StoreU(hn::MulAdd(xi, ci, hn::Mul(xr, cr)), d, u_re + k);
            hn::StoreU(hn::NegMulAdd(xr, ci, hn::Mul(xi, cr)), d, u_im + k);
        } else {
            hn::StoreU(hn::NegMulAdd(xi, ci, hn::Mul(xr, cr)), d, u_re + k);
            hn::StoreU(hn::MulAdd(xr, ci, hn::Mul(xi, cr)), d, u_im + k);
        }
    }
    for (; k < src_len; ++k) {
        const T xr = src[k].re, xi = src[k].im;
        const T cr = chirp_re[k], ci = chirp_im[k];
        if constexpr (!Inverse) {
            u_re[k] = xr * cr + xi * ci;
            u_im[k] = xi * cr - xr * ci;
        } else {
            u_re[k] = xr * cr - xi * ci;
            u_im[k] = xr * ci + xi * cr;
        }
    }
    if (src_len < conv_m) {
        mem_zero(u_re + src_len, (conv_m - src_len) * sizeof(T));
        mem_zero(u_im + src_len, (conv_m - src_len) * sizeof(T));
    }
}

template <typename T, bool Inverse>
void hwy_bluestein_pre_chirp_soa_dir(const T* src_re, const T* src_im, usize n, usize conv_m,
                                     const T* chirp_re, const T* chirp_im,
                                     T* u_re, T* u_im) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize k = 0;
    for (; k + lanes <= n; k += lanes) {
        const auto xr = hn::LoadU(d, src_re + k);
        const auto xi = hn::LoadU(d, src_im + k);
        const auto cr = hn::LoadU(d, chirp_re + k);
        const auto ci = hn::LoadU(d, chirp_im + k);
        if constexpr (!Inverse) {
            hn::StoreU(hn::MulAdd(xi, ci, hn::Mul(xr, cr)), d, u_re + k);
            hn::StoreU(hn::NegMulAdd(xr, ci, hn::Mul(xi, cr)), d, u_im + k);
        } else {
            hn::StoreU(hn::NegMulAdd(xi, ci, hn::Mul(xr, cr)), d, u_re + k);
            hn::StoreU(hn::MulAdd(xr, ci, hn::Mul(xi, cr)), d, u_im + k);
        }
    }
    for (; k < n; ++k) {
        const T xr = src_re[k], xi = src_im[k];
        const T cr = chirp_re[k], ci = chirp_im[k];
        if constexpr (!Inverse) {
            u_re[k] = xr * cr + xi * ci;
            u_im[k] = xi * cr - xr * ci;
        } else {
            u_re[k] = xr * cr - xi * ci;
            u_im[k] = xr * ci + xi * cr;
        }
    }
    if (n < conv_m) {
        mem_zero(u_re + n, (conv_m - n) * sizeof(T));
        mem_zero(u_im + n, (conv_m - n) * sizeof(T));
    }
}

template <typename T, bool Inverse>
void hwy_bluestein_pointwise_mul_dir(T* u_re, T* u_im,
                                     const T* vf_re, const T* vf_im,
                                     usize conv_m) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= conv_m; i += lanes) {
        const auto ur = hn::LoadU(d, u_re + i);
        const auto ui = hn::LoadU(d, u_im + i);
        const auto vr = hn::LoadU(d, vf_re + i);
        const auto vi = hn::LoadU(d, vf_im + i);
        if constexpr (!Inverse) {
            hn::StoreU(hn::NegMulAdd(ui, vi, hn::Mul(ur, vr)), d, u_re + i);
            hn::StoreU(hn::MulAdd(ur, vi, hn::Mul(ui, vr)), d, u_im + i);
        } else {
            hn::StoreU(hn::MulAdd(ui, vi, hn::Mul(ur, vr)), d, u_re + i);
            hn::StoreU(hn::NegMulAdd(ur, vi, hn::Mul(ui, vr)), d, u_im + i);
        }
    }
    for (; i < conv_m; ++i) {
        const T ur = u_re[i], ui = u_im[i];
        const T vr = vf_re[i], vi = vf_im[i];
        if constexpr (!Inverse) {
            u_re[i] = ur * vr - ui * vi;
            u_im[i] = ur * vi + ui * vr;
        } else {
            u_re[i] = ur * vr + ui * vi;
            u_im[i] = ui * vr - ur * vi;
        }
    }
}

template <typename T, bool Inverse>
void hwy_bluestein_post_chirp_dir(const T* u_re, const T* u_im, usize n,
                                  const T* chirp_re, const T* chirp_im,
                                  T combined_scale, Complex<T>* dst) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_s = hn::Set(d, combined_scale);
    usize k = 0;
    for (; k + lanes <= n; k += lanes) {
        const auto ur = hn::LoadU(d, u_re + k);
        const auto ui = hn::LoadU(d, u_im + k);
        const auto cr = hn::LoadU(d, chirp_re + k);
        const auto ci = hn::LoadU(d, chirp_im + k);
        hn::Vec<decltype(d)> or_v, oi_v;
        if constexpr (!Inverse) {
            or_v = hn::Mul(v_s, hn::MulAdd(ui, ci, hn::Mul(ur, cr)));
            oi_v = hn::Mul(v_s, hn::NegMulAdd(ur, ci, hn::Mul(ui, cr)));
        } else {
            or_v = hn::Mul(v_s, hn::NegMulAdd(ui, ci, hn::Mul(ur, cr)));
            oi_v = hn::Mul(v_s, hn::MulAdd(ur, ci, hn::Mul(ui, cr)));
        }
        hn::StoreInterleaved2(or_v, oi_v, d, reinterpret_cast<T*>(dst + k));
    }
    for (; k < n; ++k) {
        const T ur = u_re[k], ui = u_im[k];
        const T cr = chirp_re[k], ci = chirp_im[k];
        if constexpr (!Inverse) {
            dst[k] = Complex<T>((ur * cr + ui * ci) * combined_scale,
                                (ui * cr - ur * ci) * combined_scale);
        } else {
            dst[k] = Complex<T>((ur * cr - ui * ci) * combined_scale,
                                (ur * ci + ui * cr) * combined_scale);
        }
    }
}

template <typename T, bool Inverse>
void hwy_bluestein_post_chirp_soa_dir(const T* u_re, const T* u_im, usize n,
                                      const T* chirp_re, const T* chirp_im,
                                      T combined_scale, T* dst_re, T* dst_im) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto v_s = hn::Set(d, combined_scale);
    usize k = 0;
    for (; k + lanes <= n; k += lanes) {
        const auto ur = hn::LoadU(d, u_re + k);
        const auto ui = hn::LoadU(d, u_im + k);
        const auto cr = hn::LoadU(d, chirp_re + k);
        const auto ci = hn::LoadU(d, chirp_im + k);
        if constexpr (!Inverse) {
            hn::StoreU(hn::Mul(v_s, hn::MulAdd(ui, ci, hn::Mul(ur, cr))), d, dst_re + k);
            hn::StoreU(hn::Mul(v_s, hn::NegMulAdd(ur, ci, hn::Mul(ui, cr))), d, dst_im + k);
        } else {
            hn::StoreU(hn::Mul(v_s, hn::NegMulAdd(ui, ci, hn::Mul(ur, cr))), d, dst_re + k);
            hn::StoreU(hn::Mul(v_s, hn::MulAdd(ur, ci, hn::Mul(ui, cr))), d, dst_im + k);
        }
    }
    for (; k < n; ++k) {
        const T ur = u_re[k], ui = u_im[k];
        const T cr = chirp_re[k], ci = chirp_im[k];
        if constexpr (!Inverse) {
            dst_re[k] = (ur * cr + ui * ci) * combined_scale;
            dst_im[k] = (ui * cr - ur * ci) * combined_scale;
        } else {
            dst_re[k] = (ur * cr - ui * ci) * combined_scale;
            dst_im[k] = (ur * ci + ui * cr) * combined_scale;
        }
    }
}

// --- Highway Export Wrappers ---

void RfftUntwistF64(const f64* z_re, const f64* z_im, usize n,
                    const f64* ar, const f64* ai, const f64* fr, const f64* fi, f64 scale,
                    c64* dst, bool write_conjugate_tail) {
    if (write_conjugate_tail) {
        hwy_rfft_untwist_body<f64, true>(z_re, z_im, n, ar, ai, fr, fi, scale, dst);
    } else {
        hwy_rfft_untwist_body<f64, false>(z_re, z_im, n, ar, ai, fr, fi, scale, dst);
    }
}

void RfftUntwistF32(const f32* z_re, const f32* z_im, usize n,
                    const f32* ar, const f32* ai, const f32* fr, const f32* fi, f32 scale,
                    c32* dst, bool write_conjugate_tail) {
    if (write_conjugate_tail) {
        hwy_rfft_untwist_body<f32, true>(z_re, z_im, n, ar, ai, fr, fi, scale, dst);
    } else {
        hwy_rfft_untwist_body<f32, false>(z_re, z_im, n, ar, ai, fr, fi, scale, dst);
    }
}

void IrfftTwistF64(const c64* half_src, usize n,
                   const f64* ar, const f64* ai, const f64* fr, const f64* fi,
                   f64* z_re, f64* z_im) {
    hwy_irfft_twist_body(half_src, n, ar, ai, fr, fi, z_re, z_im);
}

void IrfftTwistF32(const c32* half_src, usize n,
                   const f32* ar, const f32* ai, const f32* fr, const f32* fi,
                   f32* z_re, f32* z_im) {
    hwy_irfft_twist_body(half_src, n, ar, ai, fr, fi, z_re, z_im);
}

void BluesteinPreChirpF64(const c64* src, usize src_len, usize conv_m,
                          const f64* cr, const f64* ci, FftDirection dir, f64* ur, f64* ui) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pre_chirp_dir<f64, false>(src, src_len, conv_m, cr, ci, ur, ui);
    } else {
        hwy_bluestein_pre_chirp_dir<f64, true>(src, src_len, conv_m, cr, ci, ur, ui);
    }
}

void BluesteinPreChirpF32(const c32* src, usize src_len, usize conv_m,
                          const f32* cr, const f32* ci, FftDirection dir, f32* ur, f32* ui) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pre_chirp_dir<f32, false>(src, src_len, conv_m, cr, ci, ur, ui);
    } else {
        hwy_bluestein_pre_chirp_dir<f32, true>(src, src_len, conv_m, cr, ci, ur, ui);
    }
}

void BluesteinPreChirpSoaF64(const f64* sr, const f64* si, usize n, usize conv_m,
                             const f64* cr, const f64* ci, FftDirection dir, f64* ur, f64* ui) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pre_chirp_soa_dir<f64, false>(sr, si, n, conv_m, cr, ci, ur, ui);
    } else {
        hwy_bluestein_pre_chirp_soa_dir<f64, true>(sr, si, n, conv_m, cr, ci, ur, ui);
    }
}

void BluesteinPreChirpSoaF32(const f32* sr, const f32* si, usize n, usize conv_m,
                             const f32* cr, const f32* ci, FftDirection dir, f32* ur, f32* ui) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pre_chirp_soa_dir<f32, false>(sr, si, n, conv_m, cr, ci, ur, ui);
    } else {
        hwy_bluestein_pre_chirp_soa_dir<f32, true>(sr, si, n, conv_m, cr, ci, ur, ui);
    }
}

void BluesteinPointwiseMulF64(f64* ur, f64* ui, const f64* vr, const f64* vi, usize conv_m, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pointwise_mul_dir<f64, false>(ur, ui, vr, vi, conv_m);
    } else {
        hwy_bluestein_pointwise_mul_dir<f64, true>(ur, ui, vr, vi, conv_m);
    }
}

void BluesteinPointwiseMulF32(f32* ur, f32* ui, const f32* vr, const f32* vi, usize conv_m, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_pointwise_mul_dir<f32, false>(ur, ui, vr, vi, conv_m);
    } else {
        hwy_bluestein_pointwise_mul_dir<f32, true>(ur, ui, vr, vi, conv_m);
    }
}

void BluesteinPostChirpF64(const f64* ur, const f64* ui, usize n,
                           const f64* cr, const f64* ci, FftDirection dir, f64 s, c64* dst) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_post_chirp_dir<f64, false>(ur, ui, n, cr, ci, s, dst);
    } else {
        hwy_bluestein_post_chirp_dir<f64, true>(ur, ui, n, cr, ci, s, dst);
    }
}

void BluesteinPostChirpF32(const f32* ur, const f32* ui, usize n,
                           const f32* cr, const f32* ci, FftDirection dir, f32 s, c32* dst) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_post_chirp_dir<f32, false>(ur, ui, n, cr, ci, s, dst);
    } else {
        hwy_bluestein_post_chirp_dir<f32, true>(ur, ui, n, cr, ci, s, dst);
    }
}

void BluesteinPostChirpSoaF64(const f64* ur, const f64* ui, usize n,
                              const f64* cr, const f64* ci, FftDirection dir, f64 s, f64* dr, f64* di) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_post_chirp_soa_dir<f64, false>(ur, ui, n, cr, ci, s, dr, di);
    } else {
        hwy_bluestein_post_chirp_soa_dir<f64, true>(ur, ui, n, cr, ci, s, dr, di);
    }
}

void BluesteinPostChirpSoaF32(const f32* ur, const f32* ui, usize n,
                              const f32* cr, const f32* ci, FftDirection dir, f32 s, f32* dr, f32* di) {
    if (dir == FftDirection::Forward) {
        hwy_bluestein_post_chirp_soa_dir<f32, false>(ur, ui, n, cr, ci, s, dr, di);
    } else {
        hwy_bluestein_post_chirp_soa_dir<f32, true>(ur, ui, n, cr, ci, s, dr, di);
    }
}

void RfftUntwistAosRangeF64(const c64* z, usize n,
                            const f64* ar, const f64* ai, const f64* fr, const f64* fi, f64 scale,
                            c64* dst, bool tail, usize pb, usize pe) {
    if (tail) {
        hwy_rfft_untwist_aos_range_body<f64, true>(z, n, ar, ai, fr, fi, scale, dst, pb, pe);
    } else {
        hwy_rfft_untwist_aos_range_body<f64, false>(z, n, ar, ai, fr, fi, scale, dst, pb, pe);
    }
}

void RfftUntwistAosRangeF32(const c32* z, usize n,
                            const f32* ar, const f32* ai, const f32* fr, const f32* fi, f32 scale,
                            c32* dst, bool tail, usize pb, usize pe) {
    if (tail) {
        hwy_rfft_untwist_aos_range_body<f32, true>(z, n, ar, ai, fr, fi, scale, dst, pb, pe);
    } else {
        hwy_rfft_untwist_aos_range_body<f32, false>(z, n, ar, ai, fr, fi, scale, dst, pb, pe);
    }
}

void IrfftTwistAosRangeF64(const c64* hs, usize n,
                           const f64* ar, const f64* ai, const f64* fr, const f64* fi,
                           c64* z, usize pb, usize pe) {
    hwy_irfft_twist_aos_range_body(hs, n, ar, ai, fr, fi, z, pb, pe);
}

void IrfftTwistAosRangeF32(const c32* hs, usize n,
                           const f32* ar, const f32* ai, const f32* fr, const f32* fi,
                           c32* z, usize pb, usize pe) {
    hwy_irfft_twist_aos_range_body(hs, n, ar, ai, fr, fi, z, pb, pe);
}

void TransposeC64(const c64* src, usize src_ld, c64* dst, usize dst_ld, usize rows, usize cols) {
    hwy_transpose_c64(src, src_ld, dst, dst_ld, rows, cols);
}

void TransposeC32(const c32* src, usize src_ld, c32* dst, usize dst_ld, usize rows, usize cols) {
    hwy_transpose_c32(src, src_ld, dst, dst_ld, rows, cols);
}

void SixStepTwiddleMulF64(const c64* src, c64* dst, usize n1,
                          const f64* ar, const f64* ai, const f64* fr, const f64* fi, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_six_step_twiddle_mul_store_dir<f64, false>(src, dst, n1, ar, ai, fr, fi);
    } else {
        hwy_six_step_twiddle_mul_store_dir<f64, true>(src, dst, n1, ar, ai, fr, fi);
    }
}

void SixStepTwiddleMulF32(const c32* src, c32* dst, usize n1,
                          const f32* ar, const f32* ai, const f32* fr, const f32* fi, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_six_step_twiddle_mul_store_dir<f32, false>(src, dst, n1, ar, ai, fr, fi);
    } else {
        hwy_six_step_twiddle_mul_store_dir<f32, true>(src, dst, n1, ar, ai, fr, fi);
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::fft::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::fft::detail {

HWY_EXPORT(RfftUntwistF64);
HWY_EXPORT(RfftUntwistF32);
HWY_EXPORT(IrfftTwistF64);
HWY_EXPORT(IrfftTwistF32);
HWY_EXPORT(BluesteinPreChirpF64);
HWY_EXPORT(BluesteinPreChirpF32);
HWY_EXPORT(BluesteinPreChirpSoaF64);
HWY_EXPORT(BluesteinPreChirpSoaF32);
HWY_EXPORT(BluesteinPointwiseMulF64);
HWY_EXPORT(BluesteinPointwiseMulF32);
HWY_EXPORT(BluesteinPostChirpF64);
HWY_EXPORT(BluesteinPostChirpF32);
HWY_EXPORT(BluesteinPostChirpSoaF64);
HWY_EXPORT(BluesteinPostChirpSoaF32);
HWY_EXPORT(RfftUntwistAosRangeF64);
HWY_EXPORT(RfftUntwistAosRangeF32);
HWY_EXPORT(IrfftTwistAosRangeF64);
HWY_EXPORT(IrfftTwistAosRangeF32);
HWY_EXPORT(TransposeC64);
HWY_EXPORT(TransposeC32);
HWY_EXPORT(SixStepTwiddleMulF64);
HWY_EXPORT(SixStepTwiddleMulF32);

void rfft_untwist(const f64* z_re, const f64* z_im, usize n,
                  const f64* anchor_re, const f64* anchor_im,
                  const f64* fine_re, const f64* fine_im, f64 scale,
                  c64* dst, bool write_conjugate_tail) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistF64)(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, write_conjugate_tail);
}

void rfft_untwist(const f32* z_re, const f32* z_im, usize n,
                  const f32* anchor_re, const f32* anchor_im,
                  const f32* fine_re, const f32* fine_im, f32 scale,
                  c32* dst, bool write_conjugate_tail) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistF32)(z_re, z_im, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, write_conjugate_tail);
}

void irfft_twist(const c64* half_src, usize n,
                 const f64* anchor_re, const f64* anchor_im,
                 const f64* fine_re, const f64* fine_im,
                 f64* z_re, f64* z_im) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistF64)(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z_re, z_im);
}

void irfft_twist(const c32* half_src, usize n,
                 const f32* anchor_re, const f32* anchor_im,
                 const f32* fine_re, const f32* fine_im,
                 f32* z_re, f32* z_im) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistF32)(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z_re, z_im);
}

void bluestein_pre_chirp(const c64* src, usize src_len, usize conv_m,
                         const f64* chirp_re, const f64* chirp_im,
                         FftDirection dir, f64* u_re, f64* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpF64)(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp(const c32* src, usize src_len, usize conv_m,
                         const f32* chirp_re, const f32* chirp_im,
                         FftDirection dir, f32* u_re, f32* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpF32)(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpSoaF64)(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpSoaF32)(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pointwise_mul(f64* u_re, f64* u_im,
                             const f64* vf_re, const f64* vf_im,
                             usize conv_m, FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPointwiseMulF64)(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_pointwise_mul(f32* u_re, f32* u_im,
                             const f32* vf_re, const f32* vf_im,
                             usize conv_m, FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPointwiseMulF32)(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_post_chirp(const f64* u_re, const f64* u_im, usize n,
                          const f64* chirp_re, const f64* chirp_im,
                          FftDirection dir, f64 combined_scale, c64* dst) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpF64)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp(const f32* u_re, const f32* u_im, usize n,
                          const f32* chirp_re, const f32* chirp_im,
                          FftDirection dir, f32 combined_scale, c32* dst) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpF32)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_soa(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale,
                              f64* dst_re, f64* dst_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpSoaF64)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void bluestein_post_chirp_soa(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale,
                              f32* dst_re, f32* dst_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpSoaF32)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void rfft_untwist_aos_range(const c64* z, usize n,
                            const f64* anchor_re, const f64* anchor_im,
                            const f64* fine_re, const f64* fine_im, f64 scale,
                            c64* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistAosRangeF64)(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, write_conjugate_tail, pair_beg, pair_end);
}

void rfft_untwist_aos_range(const c32* z, usize n,
                            const f32* anchor_re, const f32* anchor_im,
                            const f32* fine_re, const f32* fine_im, f32 scale,
                            c32* dst, bool write_conjugate_tail,
                            usize pair_beg, usize pair_end) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistAosRangeF32)(z, n, anchor_re, anchor_im, fine_re, fine_im, scale, dst, write_conjugate_tail, pair_beg, pair_end);
}

void irfft_twist_aos_range(const c64* half_src, usize n,
                           const f64* anchor_re, const f64* anchor_im,
                           const f64* fine_re, const f64* fine_im,
                           c64* z, usize pair_beg, usize pair_end) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistAosRangeF64)(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z, pair_beg, pair_end);
}

void irfft_twist_aos_range(const c32* half_src, usize n,
                           const f32* anchor_re, const f32* anchor_im,
                           const f32* fine_re, const f32* fine_im,
                           c32* z, usize pair_beg, usize pair_end) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistAosRangeF32)(half_src, n, anchor_re, anchor_im, fine_re, fine_im, z, pair_beg, pair_end);
}

void transpose_complex(const c64* src, usize src_ld,
                       c64* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
    HWY_DYNAMIC_DISPATCH(TransposeC64)(src, src_ld, dst, dst_ld, rows, cols);
}

void transpose_complex(const c32* src, usize src_ld,
                       c32* dst, usize dst_ld,
                       usize rows, usize cols) noexcept {
    HWY_DYNAMIC_DISPATCH(TransposeC32)(src, src_ld, dst, dst_ld, rows, cols);
}

void six_step_twiddle_mul_store(const c64* src, c64* dst, usize n1,
                                const f64* anchor_re, const f64* anchor_im,
                                const f64* fine_re, const f64* fine_im,
                                FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(SixStepTwiddleMulF64)(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im, dir);
}

void six_step_twiddle_mul_store(const c32* src, c32* dst, usize n1,
                                const f32* anchor_re, const f32* anchor_im,
                                const f32* fine_re, const f32* fine_im,
                                FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(SixStepTwiddleMulF32)(src, dst, n1, anchor_re, anchor_im, fine_re, fine_im, dir);
}

} // namespace keel::fft::detail

#endif // HWY_ONCE
