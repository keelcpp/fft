// Standalone Highway TU for planned Stockham auto-sort SoA radix-4 (+ trailing radix-2) kernels,
// fused real-input pack+stage0, half-symmetry SoA RFFT twist, and fused C2C forward/inverse transforms.

#include "fft_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fft_stockham_soa_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::fft::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
HWY_INLINE void stockham_r4_stage0_soa(const T* re_in, const T* im_in, T* re_out, T* im_out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize q = n >> 2;

    usize p = 0;
    if (q >= lanes) {
        for (; p + lanes <= q; p += lanes) {
            const auto x0_re = hn::LoadU(d, re_in + p);
            const auto x2_re = hn::LoadU(d, re_in + p + 2 * q);
            const auto t0_re = hn::Add(x0_re, x2_re);
            const auto t1_re = hn::Sub(x0_re, x2_re);

            const auto x1_re = hn::LoadU(d, re_in + p + q);
            const auto x3_re = hn::LoadU(d, re_in + p + 3 * q);
            const auto t2_re = hn::Add(x1_re, x3_re);
            const auto t3_re = hn::Sub(x1_re, x3_re);

            const auto x0_im = hn::LoadU(d, im_in + p);
            const auto x2_im = hn::LoadU(d, im_in + p + 2 * q);
            const auto t0_im = hn::Add(x0_im, x2_im);
            const auto t1_im = hn::Sub(x0_im, x2_im);

            const auto x1_im = hn::LoadU(d, im_in + p + q);
            const auto x3_im = hn::LoadU(d, im_in + p + 3 * q);
            const auto t2_im = hn::Add(x1_im, x3_im);
            const auto t3_im = hn::Sub(x1_im, x3_im);

            hn::StoreInterleaved4(hn::Add(t0_re, t2_re), hn::Add(t1_re, t3_im), hn::Sub(t0_re, t2_re),
                                  hn::Sub(t1_re, t3_im), d, re_out + 4 * p);
            hn::StoreInterleaved4(hn::Add(t0_im, t2_im), hn::Sub(t1_im, t3_re), hn::Sub(t0_im, t2_im),
                                  hn::Add(t1_im, t3_re), d, im_out + 4 * p);
        }
    }
    for (; p < q; ++p) {
        const T x0_re = re_in[p];
        const T x0_im = im_in[p];
        const T x1_re = re_in[p + q];
        const T x1_im = im_in[p + q];
        const T x2_re = re_in[p + 2 * q];
        const T x2_im = im_in[p + 2 * q];
        const T x3_re = re_in[p + 3 * q];
        const T x3_im = im_in[p + 3 * q];

        const T t0_re = x0_re + x2_re;
        const T t0_im = x0_im + x2_im;
        const T t1_re = x0_re - x2_re;
        const T t1_im = x0_im - x2_im;
        const T t2_re = x1_re + x3_re;
        const T t2_im = x1_im + x3_im;
        const T t3_re = x1_re - x3_re;
        const T t3_im = x1_im - x3_im;

        const usize ob = 4 * p;
        re_out[ob + 0] = t0_re + t2_re;
        im_out[ob + 0] = t0_im + t2_im;
        re_out[ob + 1] = t1_re + t3_im;
        im_out[ob + 1] = t1_im - t3_re;
        re_out[ob + 2] = t0_re - t2_re;
        im_out[ob + 2] = t0_im - t2_im;
        re_out[ob + 3] = t1_re - t3_im;
        im_out[ob + 3] = t1_im + t3_re;
    }
}

template <typename T, bool ConjugateInput>
HWY_INLINE void stockham_r4_fused_deinterleave_stage0(const T* interleaved_src, T* re_out, T* im_out,
                                                      usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize q = n >> 2;

    usize p = 0;
    if (q >= lanes) {
        for (; p + lanes <= q; p += lanes) {
            hn::Vec<decltype(d)> x0_re, x0_im, x2_re, x2_im;
            hn::LoadInterleaved2(d, interleaved_src + 2 * p, x0_re, x0_im);
            hn::LoadInterleaved2(d, interleaved_src + 2 * (p + 2 * q), x2_re, x2_im);
            if constexpr (ConjugateInput) {
                x0_im = hn::Neg(x0_im);
                x2_im = hn::Neg(x2_im);
            }
            const auto t0_re = hn::Add(x0_re, x2_re);
            const auto t1_re = hn::Sub(x0_re, x2_re);
            const auto t0_im = hn::Add(x0_im, x2_im);
            const auto t1_im = hn::Sub(x0_im, x2_im);

            hn::Vec<decltype(d)> x1_re, x1_im, x3_re, x3_im;
            hn::LoadInterleaved2(d, interleaved_src + 2 * (p + q), x1_re, x1_im);
            hn::LoadInterleaved2(d, interleaved_src + 2 * (p + 3 * q), x3_re, x3_im);
            if constexpr (ConjugateInput) {
                x1_im = hn::Neg(x1_im);
                x3_im = hn::Neg(x3_im);
            }
            const auto t2_re = hn::Add(x1_re, x3_re);
            const auto t3_re = hn::Sub(x1_re, x3_re);
            const auto t2_im = hn::Add(x1_im, x3_im);
            const auto t3_im = hn::Sub(x1_im, x3_im);

            hn::StoreInterleaved4(hn::Add(t0_re, t2_re), hn::Add(t1_re, t3_im), hn::Sub(t0_re, t2_re),
                                  hn::Sub(t1_re, t3_im), d, re_out + 4 * p);
            hn::StoreInterleaved4(hn::Add(t0_im, t2_im), hn::Sub(t1_im, t3_re), hn::Sub(t0_im, t2_im),
                                  hn::Add(t1_im, t3_re), d, im_out + 4 * p);
        }
    }
    for (; p < q; ++p) {
        const T x0_re = interleaved_src[2 * p];
        const T x0_im = ConjugateInput ? -interleaved_src[2 * p + 1] : interleaved_src[2 * p + 1];
        const T x1_re = interleaved_src[2 * (p + q)];
        const T x1_im = ConjugateInput ? -interleaved_src[2 * (p + q) + 1] : interleaved_src[2 * (p + q) + 1];
        const T x2_re = interleaved_src[2 * (p + 2 * q)];
        const T x2_im = ConjugateInput ? -interleaved_src[2 * (p + 2 * q) + 1] : interleaved_src[2 * (p + 2 * q) + 1];
        const T x3_re = interleaved_src[2 * (p + 3 * q)];
        const T x3_im = ConjugateInput ? -interleaved_src[2 * (p + 3 * q) + 1] : interleaved_src[2 * (p + 3 * q) + 1];

        const T t0_re = x0_re + x2_re;
        const T t0_im = x0_im + x2_im;
        const T t1_re = x0_re - x2_re;
        const T t1_im = x0_im - x2_im;
        const T t2_re = x1_re + x3_re;
        const T t2_im = x1_im + x3_im;
        const T t3_re = x1_re - x3_re;
        const T t3_im = x1_im - x3_im;

        const usize ob = 4 * p;
        re_out[ob + 0] = t0_re + t2_re;
        im_out[ob + 0] = t0_im + t2_im;
        re_out[ob + 1] = t1_re + t3_im;
        im_out[ob + 1] = t1_im - t3_re;
        re_out[ob + 2] = t0_re - t2_re;
        im_out[ob + 2] = t0_im - t2_im;
        re_out[ob + 3] = t1_re - t3_im;
        im_out[ob + 3] = t1_im + t3_re;
    }
}

template <typename T>
HWY_NOINLINE void stockham_r4_stage_general(const T* re_in, const T* im_in, T* re_out, T* im_out, usize n, usize m,
                                            const T* tw) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize quarter = n >> 2;
    const usize q = quarter / m;

    const T* sw1r = tw;
    const T* sw1i = tw + m;
    const T* sw2r = tw + 2 * m;
    const T* sw2i = tw + 3 * m;
    const T* sw3r = tw + 4 * m;
    const T* sw3i = tw + 5 * m;

    for (usize p = 0; p < q; ++p) {
        const usize ib = p * m;
        const usize ob = 4 * p * m;
        usize k = 0;
        if (m >= lanes) {
            for (; k + lanes <= m; k += lanes) {
                const auto v_re = hn::LoadU(d, re_in + ib + quarter + k);
                const auto v_im = hn::LoadU(d, im_in + ib + quarter + k);
                const auto w1r = hn::LoadU(d, sw1r + k);
                const auto w1i = hn::LoadU(d, sw1i + k);
                const auto x1re = hn::NegMulAdd(v_im, w1i, hn::Mul(v_re, w1r));
                const auto x1im = hn::MulAdd(v_im, w1r, hn::Mul(v_re, w1i));

                const auto z_re = hn::LoadU(d, re_in + ib + 3 * quarter + k);
                const auto z_im = hn::LoadU(d, im_in + ib + 3 * quarter + k);
                const auto w3r = hn::LoadU(d, sw3r + k);
                const auto w3i = hn::LoadU(d, sw3i + k);
                const auto x3re = hn::NegMulAdd(z_im, w3i, hn::Mul(z_re, w3r));
                const auto x3im = hn::MulAdd(z_im, w3r, hn::Mul(z_re, w3i));

                const auto cre = hn::Add(x1re, x3re);
                const auto cim = hn::Add(x1im, x3im);
                const auto dre = hn::Sub(x1re, x3re);
                const auto dim = hn::Sub(x1im, x3im);

                const auto w_re = hn::LoadU(d, re_in + ib + 2 * quarter + k);
                const auto w_im = hn::LoadU(d, im_in + ib + 2 * quarter + k);
                const auto w2r = hn::LoadU(d, sw2r + k);
                const auto w2i = hn::LoadU(d, sw2i + k);
                const auto x2re = hn::NegMulAdd(w_im, w2i, hn::Mul(w_re, w2r));
                const auto x2im = hn::MulAdd(w_im, w2r, hn::Mul(w_re, w2i));

                const auto u_re = hn::LoadU(d, re_in + ib + k);
                const auto u_im = hn::LoadU(d, im_in + ib + k);

                const auto are = hn::Add(u_re, x2re);
                hn::StoreU(hn::Add(are, cre), d, re_out + ob + k);
                hn::StoreU(hn::Sub(are, cre), d, re_out + ob + 2 * m + k);

                const auto aim = hn::Add(u_im, x2im);
                hn::StoreU(hn::Add(aim, cim), d, im_out + ob + k);
                hn::StoreU(hn::Sub(aim, cim), d, im_out + ob + 2 * m + k);

                const auto bre = hn::Sub(u_re, x2re);
                hn::StoreU(hn::Add(bre, dim), d, re_out + ob + m + k);
                hn::StoreU(hn::Sub(bre, dim), d, re_out + ob + 3 * m + k);

                const auto bim = hn::Sub(u_im, x2im);
                hn::StoreU(hn::Sub(bim, dre), d, im_out + ob + m + k);
                hn::StoreU(hn::Add(bim, dre), d, im_out + ob + 3 * m + k);
            }
        }
        for (; k < m; ++k) {
            const T u_re = re_in[ib + k];
            const T u_im = im_in[ib + k];
            const T v_re = re_in[ib + quarter + k];
            const T v_im = im_in[ib + quarter + k];
            const T w_re = re_in[ib + 2 * quarter + k];
            const T w_im = im_in[ib + 2 * quarter + k];
            const T z_re = re_in[ib + 3 * quarter + k];
            const T z_im = im_in[ib + 3 * quarter + k];

            const T x1re = v_re * sw1r[k] - v_im * sw1i[k];
            const T x1im = v_re * sw1i[k] + v_im * sw1r[k];
            const T x2re = w_re * sw2r[k] - w_im * sw2i[k];
            const T x2im = w_re * sw2i[k] + w_im * sw2r[k];
            const T x3re = z_re * sw3r[k] - z_im * sw3i[k];
            const T x3im = z_re * sw3i[k] + z_im * sw3r[k];

            const T are = u_re + x2re;
            const T aim = u_im + x2im;
            const T bre = u_re - x2re;
            const T bim = u_im - x2im;
            const T cre = x1re + x3re;
            const T cim = x1im + x3im;
            const T dre = x1re - x3re;
            const T dim = x1im - x3im;

            re_out[ob + k] = are + cre;
            im_out[ob + k] = aim + cim;
            re_out[ob + m + k] = bre + dim;
            im_out[ob + m + k] = bim - dre;
            re_out[ob + 2 * m + k] = are - cre;
            im_out[ob + 2 * m + k] = aim - cim;
            re_out[ob + 3 * m + k] = bre - dim;
            im_out[ob + 3 * m + k] = bim + dre;
        }
    }
}

template <typename T>
HWY_NOINLINE void stockham_r4_stage_m4(const T* re_in, const T* im_in, T* re_out, T* im_out, usize n,
                                       const T* tw) noexcept {
    const hn::CappedTag<T, 4> d4;
    if (hn::Lanes(d4) != 4) {
        stockham_r4_stage_general<T>(re_in, im_in, re_out, im_out, n, 4, tw);
        return;
    }

    const usize quarter = n >> 2;
    const usize q = n >> 4;

    const auto w1r = hn::LoadU(d4, tw);
    const auto w1i = hn::LoadU(d4, tw + 4);
    const auto w2r = hn::LoadU(d4, tw + 8);
    const auto w2i = hn::LoadU(d4, tw + 12);
    const auto w3r = hn::LoadU(d4, tw + 16);
    const auto w3i = hn::LoadU(d4, tw + 20);

    for (usize p = 0; p < q; ++p) {
        const usize ib = 4 * p;
        const usize ob = 16 * p;

        const auto v_re = hn::LoadU(d4, re_in + ib + quarter);
        const auto v_im = hn::LoadU(d4, im_in + ib + quarter);
        const auto x1re = hn::NegMulAdd(v_im, w1i, hn::Mul(v_re, w1r));
        const auto x1im = hn::MulAdd(v_im, w1r, hn::Mul(v_re, w1i));

        const auto z_re = hn::LoadU(d4, re_in + ib + 3 * quarter);
        const auto z_im = hn::LoadU(d4, im_in + ib + 3 * quarter);
        const auto x3re = hn::NegMulAdd(z_im, w3i, hn::Mul(z_re, w3r));
        const auto x3im = hn::MulAdd(z_im, w3r, hn::Mul(z_re, w3i));

        const auto cre = hn::Add(x1re, x3re);
        const auto cim = hn::Add(x1im, x3im);
        const auto dre = hn::Sub(x1re, x3re);
        const auto dim = hn::Sub(x1im, x3im);

        const auto w_re = hn::LoadU(d4, re_in + ib + 2 * quarter);
        const auto w_im = hn::LoadU(d4, im_in + ib + 2 * quarter);
        const auto x2re = hn::NegMulAdd(w_im, w2i, hn::Mul(w_re, w2r));
        const auto x2im = hn::MulAdd(w_im, w2r, hn::Mul(w_re, w2i));

        const auto u_re = hn::LoadU(d4, re_in + ib);
        const auto u_im = hn::LoadU(d4, im_in + ib);

        const auto are = hn::Add(u_re, x2re);
        hn::StoreU(hn::Add(are, cre), d4, re_out + ob);
        hn::StoreU(hn::Sub(are, cre), d4, re_out + ob + 8);

        const auto aim = hn::Add(u_im, x2im);
        hn::StoreU(hn::Add(aim, cim), d4, im_out + ob);
        hn::StoreU(hn::Sub(aim, cim), d4, im_out + ob + 8);

        const auto bre = hn::Sub(u_re, x2re);
        hn::StoreU(hn::Add(bre, dim), d4, re_out + ob + 4);
        hn::StoreU(hn::Sub(bre, dim), d4, re_out + ob + 12);

        const auto bim = hn::Sub(u_im, x2im);
        hn::StoreU(hn::Sub(bim, dre), d4, im_out + ob + 4);
        hn::StoreU(hn::Add(bim, dre), d4, im_out + ob + 12);
    }
}

template <typename T>
HWY_NOINLINE void stockham_r2_final_stage(const T* re_in, const T* im_in, T* re_out, T* im_out, usize n,
                                          const T* tw) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize m = n >> 1;
    const T* wr = tw;
    const T* wi = tw + m;

    usize k = 0;
    if (m >= lanes) {
        for (; k + lanes <= m; k += lanes) {
            const auto v_re = hn::LoadU(d, re_in + m + k);
            const auto v_im = hn::LoadU(d, im_in + m + k);
            const auto wre = hn::LoadU(d, wr + k);
            const auto wim = hn::LoadU(d, wi + k);

            const auto bv_re = hn::NegMulAdd(v_im, wim, hn::Mul(v_re, wre));
            const auto bv_im = hn::MulAdd(v_im, wre, hn::Mul(v_re, wim));

            const auto u_re = hn::LoadU(d, re_in + k);
            const auto u_im = hn::LoadU(d, im_in + k);

            hn::StoreU(hn::Add(u_re, bv_re), d, re_out + k);
            hn::StoreU(hn::Add(u_im, bv_im), d, im_out + k);
            hn::StoreU(hn::Sub(u_re, bv_re), d, re_out + m + k);
            hn::StoreU(hn::Sub(u_im, bv_im), d, im_out + m + k);
        }
    }
    for (; k < m; ++k) {
        const T u_re = re_in[k];
        const T u_im = im_in[k];
        const T v_re = re_in[m + k];
        const T v_im = im_in[m + k];
        const T bv_re = v_re * wr[k] - v_im * wi[k];
        const T bv_im = v_re * wi[k] + v_im * wr[k];
        re_out[k] = u_re + bv_re;
        im_out[k] = u_im + bv_im;
        re_out[m + k] = u_re - bv_re;
        im_out[m + k] = u_im - bv_im;
    }
}

template <typename T>
HWY_INLINE void stockham_remaining_stages(T*& cur_re, T*& cur_im, T*& nxt_re, T*& nxt_im, usize n,
                                          const T* stage_tw) noexcept {
    const T* tw = stage_tw;
    usize m = 4;
    while (4 * m <= n) {
        if (m == 4) {
            stockham_r4_stage_m4<T>(cur_re, cur_im, nxt_re, nxt_im, n, tw);
        } else {
            stockham_r4_stage_general<T>(cur_re, cur_im, nxt_re, nxt_im, n, m, tw);
        }
        tw += 6 * m;
        m <<= 2;
        keel::swap(cur_re, nxt_re);
        keel::swap(cur_im, nxt_im);
    }
    if (2 * m == n) {
        stockham_r2_final_stage<T>(cur_re, cur_im, nxt_re, nxt_im, n, tw);
        keel::swap(cur_re, nxt_re);
        keel::swap(cur_im, nxt_im);
    }
}

// Half-symmetry SoA RFFT twist: processes k = 1 .. quarter - 1 and produces 4 bins per lane
// (X[k], X[half - k], and when WriteConjugateTail: X[half + k], X[n - k]) from a single twiddle multiply.
template <typename T, typename Cplx, bool WriteConjugateTail>
HWY_NOINLINE void rfft_twist_soa_body(const T* z_re, const T* z_im, usize n, const T* twist_re, const T* twist_im,
                                      T scale, Cplx* dst) noexcept {
    const usize half = n >> 1;
    const usize quarter = half >> 1;

    const T z0_re = z_re[0];
    const T z0_im = z_im[0];
    dst[0] = Cplx((z0_re + z0_im) * scale, T(0));
    dst[half] = Cplx((z0_re - z0_im) * scale, T(0));

    if (quarter > 0) {
        const T zq_re = z_re[quarter] * scale;
        const T zq_im = z_im[quarter] * scale;
        dst[quarter] = Cplx(zq_re, -zq_im);
        if constexpr (WriteConjugateTail) {
            dst[half + quarter] = Cplx(zq_re, zq_im);
        }
    }

    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T half_scale = T(0.5) * scale;
    const auto v_hs = hn::Set(d, half_scale);

    usize k = 1;
    if (quarter >= 1 + lanes) {
        for (; k + lanes <= quarter; k += lanes) {
            const auto zk_re = hn::LoadU(d, z_re + k);
            const auto zk_im = hn::LoadU(d, z_im + k);

            const usize j_lo = half - k - lanes + 1;
            const auto zj_re = hn::Reverse(d, hn::LoadU(d, z_re + j_lo));
            const auto zj_im_neg = hn::Neg(hn::Reverse(d, hn::LoadU(d, z_im + j_lo)));

            const auto e_re = hn::Mul(v_hs, hn::Add(zk_re, zj_re));
            const auto e_im = hn::Mul(v_hs, hn::Add(zk_im, zj_im_neg));
            const auto d_re = hn::Mul(v_hs, hn::Sub(zk_re, zj_re));
            const auto d_im = hn::Mul(v_hs, hn::Sub(zk_im, zj_im_neg));

            const auto o_re = d_im;
            const auto o_im = hn::Neg(d_re);

            const auto wk_re = hn::LoadU(d, twist_re + k);
            const auto wk_im = hn::LoadU(d, twist_im + k);

            const auto wo_re = hn::NegMulAdd(wk_im, o_im, hn::Mul(wk_re, o_re));
            const auto wo_im = hn::MulAdd(wk_im, o_re, hn::Mul(wk_re, o_im));

            const auto xk_re = hn::Add(e_re, wo_re);
            const auto xk_im = hn::Add(e_im, wo_im);
            hn::StoreInterleaved2(xk_re, xk_im, d, reinterpret_cast<T*>(dst + k));

            const auto xj_re = hn::Sub(e_re, wo_re);
            const auto xj_im_pos = hn::Sub(e_im, wo_im);
            hn::StoreInterleaved2(hn::Reverse(d, xj_re), hn::Neg(hn::Reverse(d, xj_im_pos)), d,
                                  reinterpret_cast<T*>(dst + j_lo));

            if constexpr (WriteConjugateTail) {
                hn::StoreInterleaved2(xj_re, xj_im_pos, d, reinterpret_cast<T*>(dst + half + k));
                hn::StoreInterleaved2(hn::Reverse(d, xk_re), hn::Neg(hn::Reverse(d, xk_im)), d,
                                      reinterpret_cast<T*>(dst + (n - k - lanes + 1)));
            }
        }
    }

    for (; k < quarter; ++k) {
        const T zk_re = z_re[k];
        const T zk_im = z_im[k];
        const T zj_re = z_re[half - k];
        const T zj_im = -z_im[half - k];

        const T e_re = half_scale * (zk_re + zj_re);
        const T e_im = half_scale * (zk_im + zj_im);
        const T d_re = half_scale * (zk_re - zj_re);
        const T d_im = half_scale * (zk_im - zj_im);

        const T o_re = d_im;
        const T o_im = -d_re;

        const T wk_re = twist_re[k];
        const T wk_im = twist_im[k];
        const T wo_re = wk_re * o_re - wk_im * o_im;
        const T wo_im = wk_re * o_im + wk_im * o_re;

        const T xk_re = e_re + wo_re;
        const T xk_im = e_im + wo_im;
        const T xj_re = e_re - wo_re;
        const T xj_im_pos = e_im - wo_im;

        dst[k] = Cplx(xk_re, xk_im);
        dst[half - k] = Cplx(xj_re, -xj_im_pos);
        if constexpr (WriteConjugateTail) {
            dst[half + k] = Cplx(xj_re, xj_im_pos);
            dst[n - k] = Cplx(xk_re, -xk_im);
        }
    }
}

template <typename T>
HWY_INLINE void pack_real_unit_stride(const T* src, usize use_len, usize half, T* re, T* im) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize full_pairs = use_len >> 1;

    usize m = 0;
    if (full_pairs >= lanes) {
        for (; m + lanes <= full_pairs; m += lanes) {
            hn::Vec<decltype(d)> vr, vi;
            hn::LoadInterleaved2(d, src + 2 * m, vr, vi);
            hn::StoreU(vr, d, re + m);
            hn::StoreU(vi, d, im + m);
        }
    }
    for (; m < full_pairs; ++m) {
        re[m] = src[2 * m];
        im[m] = src[2 * m + 1];
    }
    usize zero_from = full_pairs;
    if ((use_len & 1u) != 0u) {
        re[full_pairs] = src[2 * full_pairs];
        im[full_pairs] = T(0);
        zero_from = full_pairs + 1;
    }
    if (zero_from < half) {
        mem_zero(re + zero_from, (half - zero_from) * sizeof(T));
        mem_zero(im + zero_from, (half - zero_from) * sizeof(T));
    }
}

template <typename T, typename Cplx>
void stockham_soa_stages_planned_body(T* re, T* im, usize n, const T* stage_tw, T* tmp_re, T* tmp_im) noexcept {
    if (n <= 1) return;
    if (n == 2) {
        const T r0 = re[0], r1 = re[1];
        const T i0 = im[0], i1 = im[1];
        re[0] = r0 + r1;
        re[1] = r0 - r1;
        im[0] = i0 + i1;
        im[1] = i0 - i1;
        return;
    }

    stockham_r4_stage0_soa<T>(re, im, tmp_re, tmp_im, n);
    T* cur_re = tmp_re;
    T* cur_im = tmp_im;
    T* nxt_re = re;
    T* nxt_im = im;
    stockham_remaining_stages<T>(cur_re, cur_im, nxt_re, nxt_im, n, stage_tw);
    if (cur_re != re) {
        mem_copy(re, cur_re, n * sizeof(T));
        mem_copy(im, cur_im, n * sizeof(T));
    }
}

template <typename T, typename Cplx>
void c2c_pow2_planned_body(Cplx* buf, usize n, const T* stage_tw, bool inverse, T scale, T* scratch_base,
                           usize buf_stride) noexcept {
    if (n <= 1) return;
    if (n == 2) {
        const Cplx a = buf[0];
        const Cplx b = buf[1];
        buf[0] = Cplx((a.re + b.re) * scale, (a.im + b.im) * scale);
        buf[1] = Cplx((a.re - b.re) * scale, (a.im - b.im) * scale);
        return;
    }

    T* re0 = scratch_base;
    T* im0 = scratch_base + buf_stride;
    T* re1 = scratch_base + 2 * buf_stride;
    T* im1 = scratch_base + 3 * buf_stride;

    const T* raw_in = reinterpret_cast<const T*>(buf);
    if (inverse) {
        stockham_r4_fused_deinterleave_stage0<T, true>(raw_in, re1, im1, n);
    } else {
        stockham_r4_fused_deinterleave_stage0<T, false>(raw_in, re1, im1, n);
    }

    T* cur_re = re1;
    T* cur_im = im1;
    T* nxt_re = re0;
    T* nxt_im = im0;
    stockham_remaining_stages<T>(cur_re, cur_im, nxt_re, nxt_im, n, stage_tw);

    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    T* raw_out = reinterpret_cast<T*>(buf);

    if (!inverse && scale == T(1)) {
        usize k = 0;
        if (n >= lanes) {
            for (; k + lanes <= n; k += lanes) {
                hn::StoreInterleaved2(hn::LoadU(d, cur_re + k), hn::LoadU(d, cur_im + k), d, raw_out + 2 * k);
            }
        }
        for (; k < n; ++k) {
            buf[k] = Cplx(cur_re[k], cur_im[k]);
        }
    } else {
        const T im_scale = inverse ? -scale : scale;
        const auto v_re_scale = hn::Set(d, scale);
        const auto v_im_scale = hn::Set(d, im_scale);
        usize k = 0;
        if (n >= lanes) {
            for (; k + lanes <= n; k += lanes) {
                const auto vr = hn::Mul(hn::LoadU(d, cur_re + k), v_re_scale);
                const auto vi = hn::Mul(hn::LoadU(d, cur_im + k), v_im_scale);
                hn::StoreInterleaved2(vr, vi, d, raw_out + 2 * k);
            }
        }
        for (; k < n; ++k) {
            buf[k] = Cplx(cur_re[k] * scale, cur_im[k] * im_scale);
        }
    }
}

template <typename T, typename Cplx>
void rfft_pow2_batch_unit_stride_body(const T* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                      Cplx* dst_ptr, usize outer_dst_step, usize n, const T* half_stage_tw,
                                      const T* twist_tw, bool full_spectrum, T scale, T* scratch_base,
                                      usize buf_stride) noexcept {
    const usize half = n >> 1;
    const T* twist_re = twist_tw;
    const T* twist_im = twist_tw + half;

    T* re0 = scratch_base;
    T* im0 = scratch_base + buf_stride;
    T* re1 = scratch_base + 2 * buf_stride;
    T* im1 = scratch_base + 3 * buf_stride;

    const bool full_input = (use_len == n);

    for (usize o = 0; o < outer_count; ++o) {
        const T* src = src_ptr + o * outer_src_step;
        Cplx* dst = dst_ptr + o * outer_dst_step;

        T* cur_re = re0;
        T* cur_im = im0;

        if (half == 2) {
            pack_real_unit_stride<T>(src, use_len, 2, re0, im0);
            const T r0 = re0[0], r1 = re0[1];
            const T i0 = im0[0], i1 = im0[1];
            re0[0] = r0 + r1;
            re0[1] = r0 - r1;
            im0[0] = i0 + i1;
            im0[1] = i0 - i1;
        } else {
            if (full_input) {
                stockham_r4_fused_deinterleave_stage0<T, false>(src, re1, im1, half);
            } else {
                pack_real_unit_stride<T>(src, use_len, half, re0, im0);
                stockham_r4_stage0_soa<T>(re0, im0, re1, im1, half);
            }
            cur_re = re1;
            cur_im = im1;
            T* nxt_re = re0;
            T* nxt_im = im0;
            stockham_remaining_stages<T>(cur_re, cur_im, nxt_re, nxt_im, half, half_stage_tw);
        }

        if (full_spectrum) {
            rfft_twist_soa_body<T, Cplx, true>(cur_re, cur_im, n, twist_re, twist_im, scale, dst);
        } else {
            rfft_twist_soa_body<T, Cplx, false>(cur_re, cur_im, n, twist_re, twist_im, scale, dst);
        }
    }
}

void StockhamSoAStagesPlannedF64(f64* re, f64* im, usize n, const f64* stage_tw, f64* tmp_re, f64* tmp_im) {
    stockham_soa_stages_planned_body<f64, c64>(re, im, n, stage_tw, tmp_re, tmp_im);
}

void StockhamSoAStagesPlannedF32(f32* re, f32* im, usize n, const f32* stage_tw, f32* tmp_re, f32* tmp_im) {
    stockham_soa_stages_planned_body<f32, c32>(re, im, n, stage_tw, tmp_re, tmp_im);
}

void C2CPow2PlannedF64(c64* buf, usize n, const f64* stage_tw, bool inverse, f64 scale, f64* scratch_base,
                       usize buf_stride) {
    c2c_pow2_planned_body<f64, c64>(buf, n, stage_tw, inverse, scale, scratch_base, buf_stride);
}

void C2CPow2PlannedF32(c32* buf, usize n, const f32* stage_tw, bool inverse, f32 scale, f32* scratch_base,
                       usize buf_stride) {
    c2c_pow2_planned_body<f32, c32>(buf, n, stage_tw, inverse, scale, scratch_base, buf_stride);
}

void RfftPow2BatchUnitStrideF64(const f64* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                c64* dst_ptr, usize outer_dst_step, usize n, const f64* half_stage_tw,
                                const f64* twist_tw, bool full_spectrum, f64 scale, f64* scratch_base,
                                usize buf_stride) {
    rfft_pow2_batch_unit_stride_body<f64, c64>(src_ptr, use_len, outer_count, outer_src_step, dst_ptr, outer_dst_step,
                                               n, half_stage_tw, twist_tw, full_spectrum, scale, scratch_base,
                                               buf_stride);
}

void RfftPow2BatchUnitStrideF32(const f32* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                c32* dst_ptr, usize outer_dst_step, usize n, const f32* half_stage_tw,
                                const f32* twist_tw, bool full_spectrum, f32 scale, f32* scratch_base,
                                usize buf_stride) {
    rfft_pow2_batch_unit_stride_body<f32, c32>(src_ptr, use_len, outer_count, outer_src_step, dst_ptr, outer_dst_step,
                                               n, half_stage_tw, twist_tw, full_spectrum, scale, scratch_base,
                                               buf_stride);
}

} // namespace HWY_NAMESPACE
} // namespace keel::fft::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::fft::detail {

HWY_EXPORT(StockhamSoAStagesPlannedF64);
HWY_EXPORT(StockhamSoAStagesPlannedF32);
HWY_EXPORT(C2CPow2PlannedF64);
HWY_EXPORT(C2CPow2PlannedF32);
HWY_EXPORT(RfftPow2BatchUnitStrideF64);
HWY_EXPORT(RfftPow2BatchUnitStrideF32);

namespace {

// Anti-aliasing stride: offset each SoA buffer by 192 bytes (3 cache lines) so power-of-2
// quarter strides in re0/im0/re1/im1 map to disjoint L1D cache sets on 8-way 32 KiB L1D caches.
template <typename T>
[[nodiscard]] constexpr usize soa_padded_stride(usize len) noexcept {
    constexpr usize kPad = (sizeof(T) == 8) ? usize{24} : usize{48};
    return len + kPad;
}

} // namespace

void stockham_soa_stages_planned(f64* re, f64* im, usize n, const f64* stage_tw, f64* tmp_re, f64* tmp_im) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamSoAStagesPlannedF64)(re, im, n, stage_tw, tmp_re, tmp_im);
}

void stockham_soa_stages_planned(f32* re, f32* im, usize n, const f32* stage_tw, f32* tmp_re, f32* tmp_im) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamSoAStagesPlannedF32)(re, im, n, stage_tw, tmp_re, tmp_im);
}

void c2c_pow2_planned(c64* buf, usize n, const f64* stage_tw, bool inverse, f64 scale) noexcept {
    if (n <= 1) return;
    ScratchScope scratch;
    const usize buf_stride = soa_padded_stride<f64>(n);
    f64* scratch_base = (n >= 4) ? scratch.alloc<f64>(4 * buf_stride) : nullptr;
    HWY_DYNAMIC_DISPATCH(C2CPow2PlannedF64)(buf, n, stage_tw, inverse, scale, scratch_base, buf_stride);
}

void c2c_pow2_planned(c32* buf, usize n, const f32* stage_tw, bool inverse, f32 scale) noexcept {
    if (n <= 1) return;
    ScratchScope scratch;
    const usize buf_stride = soa_padded_stride<f32>(n);
    f32* scratch_base = (n >= 4) ? scratch.alloc<f32>(4 * buf_stride) : nullptr;
    HWY_DYNAMIC_DISPATCH(C2CPow2PlannedF32)(buf, n, stage_tw, inverse, scale, scratch_base, buf_stride);
}

void rfft_pow2_batch_unit_stride(const f64* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                 c64* dst_ptr, usize outer_dst_step, usize n, const f64* half_stage_tw,
                                 const f64* twist_tw, bool full_spectrum, f64 scale) noexcept {
    if (outer_count == 0) return;
    ScratchScope scratch;
    const usize half = n >> 1;
    const usize buf_stride = soa_padded_stride<f64>(half);
    f64* scratch_base = scratch.alloc<f64>(4 * buf_stride);
    HWY_DYNAMIC_DISPATCH(RfftPow2BatchUnitStrideF64)(src_ptr, use_len, outer_count, outer_src_step, dst_ptr,
                                                     outer_dst_step, n, half_stage_tw, twist_tw, full_spectrum, scale,
                                                     scratch_base, buf_stride);
}

void rfft_pow2_batch_unit_stride(const f32* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                 c32* dst_ptr, usize outer_dst_step, usize n, const f32* half_stage_tw,
                                 const f32* twist_tw, bool full_spectrum, f32 scale) noexcept {
    if (outer_count == 0) return;
    ScratchScope scratch;
    const usize half = n >> 1;
    const usize buf_stride = soa_padded_stride<f32>(half);
    f32* scratch_base = scratch.alloc<f32>(4 * buf_stride);
    HWY_DYNAMIC_DISPATCH(RfftPow2BatchUnitStrideF32)(src_ptr, use_len, outer_count, outer_src_step, dst_ptr,
                                                     outer_dst_step, n, half_stage_tw, twist_tw, full_spectrum, scale,
                                                     scratch_base, buf_stride);
}

} // namespace keel::fft::detail

#endif // HWY_ONCE
