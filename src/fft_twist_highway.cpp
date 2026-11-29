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

template <typename T, bool WriteConjugateTail>
void hwy_rfft_untwist_body(const T* z_re, const T* z_im, usize n,
                           const T* w_re, const T* w_im, T scale,
                           Complex<T>* dst) noexcept {
    const usize half = n >> 1;
    const T z0r = z_re[0];
    const T z0i = z_im[0];
    dst[0] = Complex<T>((z0r + z0i) * scale, T(0));
    dst[half] = Complex<T>((z0r - z0i) * scale, T(0));
    if (half <= 1) return;

    const hn::ScalableTag<T> d;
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

        const auto wr = hn::LoadU(d, w_re + k);
        const auto wi = hn::LoadU(d, w_im + k);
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

        const T wr = w_re[k], wi = w_im[k];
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
                          const T* w_re, const T* w_im,
                          T* z_re, T* z_im) noexcept {
    const usize half = n >> 1;
    const T x0 = half_src[0].re;
    const T xh = half_src[half].re;
    z_re[0] = T(0.5) * (x0 + xh);
    z_im[0] = T(0.5) * (x0 - xh);
    if (half <= 1) return;

    const hn::ScalableTag<T> d;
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

        const auto wr = hn::LoadU(d, w_re + k);
        const auto wi = hn::LoadU(d, w_im + k);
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

        const T wr = w_re[k], wi = w_im[k];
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
                    const f64* w_re, const f64* w_im, f64 scale,
                    c64* dst, bool write_conjugate_tail) {
    if (write_conjugate_tail) {
        hwy_rfft_untwist_body<f64, true>(z_re, z_im, n, w_re, w_im, scale, dst);
    } else {
        hwy_rfft_untwist_body<f64, false>(z_re, z_im, n, w_re, w_im, scale, dst);
    }
}

void RfftUntwistF32(const f32* z_re, const f32* z_im, usize n,
                    const f32* w_re, const f32* w_im, f32 scale,
                    c32* dst, bool write_conjugate_tail) {
    if (write_conjugate_tail) {
        hwy_rfft_untwist_body<f32, true>(z_re, z_im, n, w_re, w_im, scale, dst);
    } else {
        hwy_rfft_untwist_body<f32, false>(z_re, z_im, n, w_re, w_im, scale, dst);
    }
}

void IrfftTwistF64(const c64* half_src, usize n, const f64* w_re, const f64* w_im, f64* z_re, f64* z_im) {
    hwy_irfft_twist_body(half_src, n, w_re, w_im, z_re, z_im);
}

void IrfftTwistF32(const c32* half_src, usize n, const f32* w_re, const f32* w_im, f32* z_re, f32* z_im) {
    hwy_irfft_twist_body(half_src, n, w_re, w_im, z_re, z_im);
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

void rfft_untwist_f64(const f64* z_re, const f64* z_im, usize n,
                      const f64* w_re, const f64* w_im, f64 scale,
                      c64* dst, bool write_conjugate_tail) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistF64)(z_re, z_im, n, w_re, w_im, scale, dst, write_conjugate_tail);
}

void rfft_untwist_f32(const f32* z_re, const f32* z_im, usize n,
                      const f32* w_re, const f32* w_im, f32 scale,
                      c32* dst, bool write_conjugate_tail) noexcept {
    HWY_DYNAMIC_DISPATCH(RfftUntwistF32)(z_re, z_im, n, w_re, w_im, scale, dst, write_conjugate_tail);
}

void irfft_twist_f64(const c64* half_src, usize n,
                     const f64* w_re, const f64* w_im,
                     f64* z_re, f64* z_im) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistF64)(half_src, n, w_re, w_im, z_re, z_im);
}

void irfft_twist_f32(const c32* half_src, usize n,
                     const f32* w_re, const f32* w_im,
                     f32* z_re, f32* z_im) noexcept {
    HWY_DYNAMIC_DISPATCH(IrfftTwistF32)(half_src, n, w_re, w_im, z_re, z_im);
}

void bluestein_pre_chirp_f64(const c64* src, usize src_len, usize conv_m,
                             const f64* chirp_re, const f64* chirp_im,
                             FftDirection dir, f64* u_re, f64* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpF64)(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_f32(const c32* src, usize src_len, usize conv_m,
                             const f32* chirp_re, const f32* chirp_im,
                             FftDirection dir, f32* u_re, f32* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpF32)(src, src_len, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa_f64(const f64* src_re, const f64* src_im, usize n, usize conv_m,
                                 const f64* chirp_re, const f64* chirp_im,
                                 FftDirection dir, f64* u_re, f64* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpSoaF64)(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pre_chirp_soa_f32(const f32* src_re, const f32* src_im, usize n, usize conv_m,
                                 const f32* chirp_re, const f32* chirp_im,
                                 FftDirection dir, f32* u_re, f32* u_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPreChirpSoaF32)(src_re, src_im, n, conv_m, chirp_re, chirp_im, dir, u_re, u_im);
}

void bluestein_pointwise_mul_f64(f64* u_re, f64* u_im,
                                 const f64* vf_re, const f64* vf_im,
                                 usize conv_m, FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPointwiseMulF64)(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_pointwise_mul_f32(f32* u_re, f32* u_im,
                                 const f32* vf_re, const f32* vf_im,
                                 usize conv_m, FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPointwiseMulF32)(u_re, u_im, vf_re, vf_im, conv_m, dir);
}

void bluestein_post_chirp_f64(const f64* u_re, const f64* u_im, usize n,
                              const f64* chirp_re, const f64* chirp_im,
                              FftDirection dir, f64 combined_scale, c64* dst) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpF64)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_f32(const f32* u_re, const f32* u_im, usize n,
                              const f32* chirp_re, const f32* chirp_im,
                              FftDirection dir, f32 combined_scale, c32* dst) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpF32)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst);
}

void bluestein_post_chirp_soa_f64(const f64* u_re, const f64* u_im, usize n,
                                  const f64* chirp_re, const f64* chirp_im,
                                  FftDirection dir, f64 combined_scale,
                                  f64* dst_re, f64* dst_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpSoaF64)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

void bluestein_post_chirp_soa_f32(const f32* u_re, const f32* u_im, usize n,
                                  const f32* chirp_re, const f32* chirp_im,
                                  FftDirection dir, f32 combined_scale,
                                  f32* dst_re, f32* dst_im) noexcept {
    HWY_DYNAMIC_DISPATCH(BluesteinPostChirpSoaF32)(u_re, u_im, n, chirp_re, chirp_im, dir, combined_scale, dst_re, dst_im);
}

} // namespace keel::fft::detail

#endif // HWY_ONCE
