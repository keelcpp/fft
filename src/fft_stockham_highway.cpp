// Standalone Highway SIMD TU for Stockham mixed-radix {2, 3, 4, 5, 8} SoA butterflies.

#include "fft_portable_impl.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "fft_stockham_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::fft::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ============================================================================
// Vectorized Complex Twiddle & Radix-{2, 3, 4, 5, 8} Butterflies
// ============================================================================

template <class D, bool Inverse, class V = hn::Vec<D>>
HWY_INLINE void tw_mul_v(D /*d*/, V xr, V xi, V wr, V wi, V& tr, V& ti) noexcept {
    if constexpr (!Inverse) {
        tr = hn::NegMulAdd(xi, wi, hn::Mul(xr, wr));
        ti = hn::MulAdd(xr, wi, hn::Mul(xi, wr));
    } else {
        tr = hn::MulAdd(xi, wi, hn::Mul(xr, wr));
        ti = hn::NegMulAdd(xr, wi, hn::Mul(xi, wr));
    }
}

template <class V>
HWY_INLINE void bfly2_v(V t0r, V t0i, V t1r, V t1i,
                        V& u0r, V& u0i, V& u1r, V& u1i) noexcept {
    u0r = hn::Add(t0r, t1r);
    u0i = hn::Add(t0i, t1i);
    u1r = hn::Sub(t0r, t1r);
    u1i = hn::Sub(t0i, t1i);
}

template <class D, bool Inverse, typename T = hn::TFromD<D>, class V = hn::Vec<D>>
HWY_INLINE void bfly3_v(D d, V t0r, V t0i, V t1r, V t1i, V t2r, V t2i,
                        V& u0r, V& u0i, V& u1r, V& u1i, V& u2r, V& u2i) noexcept {
    const V v_half = hn::Set(d, T(0.5));
    const V v_s3 = hn::Set(d, as<T>(kSqrt3Over2));

    const V ar = hn::Add(t1r, t2r);
    const V ai = hn::Add(t1i, t2i);
    const V br = hn::Sub(t1r, t2r);
    const V bi = hn::Sub(t1i, t2i);

    u0r = hn::Add(t0r, ar);
    u0i = hn::Add(t0i, ai);

    const V mr = hn::NegMulAdd(v_half, ar, t0r);
    const V mi = hn::NegMulAdd(v_half, ai, t0i);
    const V cr = hn::Mul(v_s3, bi);
    const V ci = hn::Mul(v_s3, br);

    if constexpr (!Inverse) {
        u1r = hn::Add(mr, cr);
        u1i = hn::Sub(mi, ci);
        u2r = hn::Sub(mr, cr);
        u2i = hn::Add(mi, ci);
    } else {
        u1r = hn::Sub(mr, cr);
        u1i = hn::Add(mi, ci);
        u2r = hn::Add(mr, cr);
        u2i = hn::Sub(mi, ci);
    }
}

template <bool Inverse, class V>
HWY_INLINE void bfly4_v(V t0r, V t0i, V t1r, V t1i, V t2r, V t2i, V t3r, V t3i,
                        V& u0r, V& u0i, V& u1r, V& u1i, V& u2r, V& u2i, V& u3r, V& u3i) noexcept {
    const V s0r = hn::Add(t0r, t2r);
    const V s0i = hn::Add(t0i, t2i);
    const V d0r = hn::Sub(t0r, t2r);
    const V d0i = hn::Sub(t0i, t2i);

    const V s1r = hn::Add(t1r, t3r);
    const V s1i = hn::Add(t1i, t3i);
    const V d1r = hn::Sub(t1r, t3r);
    const V d1i = hn::Sub(t1i, t3i);

    u0r = hn::Add(s0r, s1r);
    u0i = hn::Add(s0i, s1i);
    u2r = hn::Sub(s0r, s1r);
    u2i = hn::Sub(s0i, s1i);

    if constexpr (!Inverse) {
        u1r = hn::Add(d0r, d1i);
        u1i = hn::Sub(d0i, d1r);
        u3r = hn::Sub(d0r, d1i);
        u3i = hn::Add(d0i, d1r);
    } else {
        u1r = hn::Sub(d0r, d1i);
        u1i = hn::Add(d0i, d1r);
        u3r = hn::Add(d0r, d1i);
        u3i = hn::Sub(d0i, d1r);
    }
}

template <class D, bool Inverse, typename T = hn::TFromD<D>, class V = hn::Vec<D>>
HWY_INLINE void bfly5_v(D d, V t0r, V t0i, V t1r, V t1i, V t2r, V t2i, V t3r, V t3i, V t4r, V t4i,
                        V& u0r, V& u0i, V& u1r, V& u1i, V& u2r, V& u2i, V& u3r, V& u3i, V& u4r, V& u4i) noexcept {
    const V c1 = hn::Set(d, as<T>(kCos2Pi5));
    const V c2 = hn::Set(d, as<T>(kCos4Pi5));
    const V s1 = hn::Set(d, as<T>(kSin2Pi5));
    const V s2 = hn::Set(d, as<T>(kSin4Pi5));

    const V a1r = hn::Add(t1r, t4r);
    const V a1i = hn::Add(t1i, t4i);
    const V a2r = hn::Add(t2r, t3r);
    const V a2i = hn::Add(t2i, t3i);
    const V b1r = hn::Sub(t1r, t4r);
    const V b1i = hn::Sub(t1i, t4i);
    const V b2r = hn::Sub(t2r, t3r);
    const V b2i = hn::Sub(t2i, t3i);

    u0r = hn::Add(t0r, hn::Add(a1r, a2r));
    u0i = hn::Add(t0i, hn::Add(a1i, a2i));

    const V m1r = hn::MulAdd(c2, a2r, hn::MulAdd(c1, a1r, t0r));
    const V m1i = hn::MulAdd(c2, a2i, hn::MulAdd(c1, a1i, t0i));
    const V m2r = hn::MulAdd(c1, a2r, hn::MulAdd(c2, a1r, t0r));
    const V m2i = hn::MulAdd(c1, a2i, hn::MulAdd(c2, a1i, t0i));

    const V pr = hn::MulAdd(s2, b2i, hn::Mul(s1, b1i));
    const V pi = hn::MulAdd(s2, b2r, hn::Mul(s1, b1r));
    const V qr = hn::NegMulAdd(s1, b2i, hn::Mul(s2, b1i));
    const V qi = hn::NegMulAdd(s1, b2r, hn::Mul(s2, b1r));

    if constexpr (!Inverse) {
        u1r = hn::Add(m1r, pr); u1i = hn::Sub(m1i, pi);
        u4r = hn::Sub(m1r, pr); u4i = hn::Add(m1i, pi);
        u2r = hn::Add(m2r, qr); u2i = hn::Sub(m2i, qi);
        u3r = hn::Sub(m2r, qr); u3i = hn::Add(m2i, qi);
    } else {
        u1r = hn::Sub(m1r, pr); u1i = hn::Add(m1i, pi);
        u4r = hn::Add(m1r, pr); u4i = hn::Sub(m1i, pi);
        u2r = hn::Sub(m2r, qr); u2i = hn::Add(m2i, qi);
        u3r = hn::Add(m2r, qr); u3i = hn::Sub(m2i, qi);
    }
}

template <class D, bool Inverse, typename T = hn::TFromD<D>, class V = hn::Vec<D>>
HWY_INLINE void bfly8_v(D d,
                        V t0r, V t0i, V t1r, V t1i, V t2r, V t2i, V t3r, V t3i,
                        V t4r, V t4i, V t5r, V t5i, V t6r, V t6i, V t7r, V t7i,
                        V& u0r, V& u0i, V& u1r, V& u1i, V& u2r, V& u2i, V& u3r, V& u3i,
                        V& u4r, V& u4i, V& u5r, V& u5i, V& u6r, V& u6i, V& u7r, V& u7i) noexcept {
    const V c8 = hn::Set(d, as<T>(kSqrt2Over2));

    V e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i;
    V o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
    bfly4_v<Inverse>(t0r, t0i, t2r, t2i, t4r, t4i, t6r, t6i, e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i);
    bfly4_v<Inverse>(t1r, t1i, t3r, t3i, t5r, t5i, t7r, t7i, o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);

    u0r = hn::Add(e0r, o0r); u0i = hn::Add(e0i, o0i);
    u4r = hn::Sub(e0r, o0r); u4i = hn::Sub(e0i, o0i);

    V v1r, v1i, v2r, v2i, v3r, v3i;
    if constexpr (!Inverse) {
        v1r = hn::Mul(c8, hn::Add(o1r, o1i));
        v1i = hn::Mul(c8, hn::Sub(o1i, o1r));
        v2r = o2i;
        v2i = hn::Neg(o2r);
        v3r = hn::Mul(c8, hn::Sub(o3i, o3r));
        v3i = hn::Neg(hn::Mul(c8, hn::Add(o3r, o3i)));
    } else {
        v1r = hn::Mul(c8, hn::Sub(o1r, o1i));
        v1i = hn::Mul(c8, hn::Add(o1i, o1r));
        v2r = hn::Neg(o2i);
        v2i = o2r;
        v3r = hn::Neg(hn::Mul(c8, hn::Add(o3r, o3i)));
        v3i = hn::Mul(c8, hn::Sub(o3r, o3i));
    }

    u1r = hn::Add(e1r, v1r); u1i = hn::Add(e1i, v1i);
    u5r = hn::Sub(e1r, v1r); u5i = hn::Sub(e1i, v1i);
    u2r = hn::Add(e2r, v2r); u2i = hn::Add(e2i, v2i);
    u6r = hn::Sub(e2r, v2r); u6i = hn::Sub(e2i, v2i);
    u3r = hn::Add(e3r, v3r); u3i = hn::Add(e3i, v3i);
    u7r = hn::Sub(e3r, v3r); u7i = hn::Sub(e3i, v3i);
}

// ============================================================================
// Stage 0 (`l == 1`): Fused AoS/SoA Load -> Twiddle-Free Butterfly -> Interleaved SoA Store
// ============================================================================

template <typename T, bool Inverse, bool SrcIsAoS>
void hwy_stage0(const void* src_ptr, const T* src_im_opt,
                T* dst_re, T* dst_im, u8 radix, usize m) noexcept {
    const auto* src_aos = static_cast<const Complex<T>*>(src_ptr);
    const auto* src_re = static_cast<const T*>(src_ptr);

    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);

    auto load_vec = [&](usize idx, hn::Vec<decltype(d)>& xr, hn::Vec<decltype(d)>& xi) noexcept {
        if constexpr (SrcIsAoS) {
            hn::LoadInterleaved2(d, reinterpret_cast<const T*>(src_aos + idx), xr, xi);
        } else {
            xr = hn::LoadU(d, src_re + idx);
            xi = hn::LoadU(d, src_im_opt + idx);
        }
    };

    usize j = 0;
    if (radix == 4) {
        for (; j + lanes <= m; j += lanes) {
            hn::Vec<decltype(d)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
            load_vec(j, x0r, x0i);
            load_vec(m + j, x1r, x1i);
            load_vec(2 * m + j, x2r, x2i);
            load_vec(3 * m + j, x3r, x3i);
            hn::Vec<decltype(d)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
            bfly4_v<Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                             u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
            hn::StoreInterleaved4(u0r, u1r, u2r, u3r, d, dst_re + 4 * j);
            hn::StoreInterleaved4(u0i, u1i, u2i, u3i, d, dst_im + 4 * j);
        }
    } else if (radix == 2) {
        for (; j + lanes <= m; j += lanes) {
            hn::Vec<decltype(d)> x0r, x0i, x1r, x1i;
            load_vec(j, x0r, x0i);
            load_vec(m + j, x1r, x1i);
            hn::Vec<decltype(d)> u0r, u0i, u1r, u1i;
            bfly2_v(x0r, x0i, x1r, x1i, u0r, u0i, u1r, u1i);
            hn::StoreInterleaved2(u0r, u1r, d, dst_re + 2 * j);
            hn::StoreInterleaved2(u0i, u1i, d, dst_im + 2 * j);
        }
    } else if (radix == 3) {
        for (; j + lanes <= m; j += lanes) {
            hn::Vec<decltype(d)> x0r, x0i, x1r, x1i, x2r, x2i;
            load_vec(j, x0r, x0i);
            load_vec(m + j, x1r, x1i);
            load_vec(2 * m + j, x2r, x2i);
            hn::Vec<decltype(d)> u0r, u0i, u1r, u1i, u2r, u2i;
            bfly3_v<decltype(d), Inverse>(d, x0r, x0i, x1r, x1i, x2r, x2i, u0r, u0i, u1r, u1i, u2r, u2i);
            hn::StoreInterleaved3(u0r, u1r, u2r, d, dst_re + 3 * j);
            hn::StoreInterleaved3(u0i, u1i, u2i, d, dst_im + 3 * j);
        }
    }

    if (j < m) {
        // Scalar tail for remaining `m - j` items
        auto load_one = [&](usize idx, T& xr, T& xi) noexcept {
            if constexpr (SrcIsAoS) {
                xr = src_aos[idx].re;
                xi = src_aos[idx].im;
            } else {
                xr = src_re[idx];
                xi = src_im_opt[idx];
            }
        };
        switch (radix) {
            case 2:
                for (; j < m; ++j) {
                    T x0r, x0i, x1r, x1i;
                    load_one(j, x0r, x0i);
                    load_one(m + j, x1r, x1i);
                    portable::bfly2(x0r, x0i, x1r, x1i,
                                    dst_re[2 * j], dst_im[2 * j], dst_re[2 * j + 1], dst_im[2 * j + 1]);
                }
                break;
            case 3:
                for (; j < m; ++j) {
                    T x0r, x0i, x1r, x1i, x2r, x2i;
                    load_one(j, x0r, x0i);
                    load_one(m + j, x1r, x1i);
                    load_one(2 * m + j, x2r, x2i);
                    portable::bfly3<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i,
                                                dst_re[3 * j], dst_im[3 * j],
                                                dst_re[3 * j + 1], dst_im[3 * j + 1],
                                                dst_re[3 * j + 2], dst_im[3 * j + 2]);
                }
                break;
            case 4:
                for (; j < m; ++j) {
                    T x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                    load_one(j, x0r, x0i);
                    load_one(m + j, x1r, x1i);
                    load_one(2 * m + j, x2r, x2i);
                    load_one(3 * m + j, x3r, x3i);
                    portable::bfly4<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                                dst_re[4 * j], dst_im[4 * j],
                                                dst_re[4 * j + 1], dst_im[4 * j + 1],
                                                dst_re[4 * j + 2], dst_im[4 * j + 2],
                                                dst_re[4 * j + 3], dst_im[4 * j + 3]);
                }
                break;
            case 5:
                for (; j < m; ++j) {
                    T x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i;
                    load_one(j, x0r, x0i);
                    load_one(m + j, x1r, x1i);
                    load_one(2 * m + j, x2r, x2i);
                    load_one(3 * m + j, x3r, x3i);
                    load_one(4 * m + j, x4r, x4i);
                    portable::bfly5<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i,
                                                dst_re[5 * j], dst_im[5 * j],
                                                dst_re[5 * j + 1], dst_im[5 * j + 1],
                                                dst_re[5 * j + 2], dst_im[5 * j + 2],
                                                dst_re[5 * j + 3], dst_im[5 * j + 3],
                                                dst_re[5 * j + 4], dst_im[5 * j + 4]);
                }
                break;
            case 8:
                for (; j < m; ++j) {
                    T xr[8], xi[8], ur[8], ui[8];
                    for (usize p = 0; p < 8; ++p) load_one(p * m + j, xr[p], xi[p]);
                    portable::bfly8<T, Inverse>(xr[0], xi[0], xr[1], xi[1], xr[2], xi[2], xr[3], xi[3],
                                                xr[4], xi[4], xr[5], xi[5], xr[6], xi[6], xr[7], xi[7],
                                                ur[0], ui[0], ur[1], ui[1], ur[2], ui[2], ur[3], ui[3],
                                                ur[4], ui[4], ur[5], ui[5], ur[6], ui[6], ur[7], ui[7]);
                    for (usize q = 0; q < 8; ++q) {
                        dst_re[8 * j + q] = ur[q];
                        dst_im[8 * j + q] = ui[q];
                    }
                }
                break;
            default:
                break;
        }
    }
}

// ============================================================================
// Vectorized Inner Sweep Helper (Parameterized on Highway Tag `D`)
// ============================================================================

template <class D, typename T, bool Inverse, bool DstIsAoS, bool UnitScale>
HWY_INLINE void sweep_radix_chunk(D d, usize& k, usize l, usize in0, usize out0, usize step_in,
                                  u8 radix, const T* src_re, const T* src_im,
                                  void* dst_ptr, T* dst_im_opt,
                                  const T* wr, const T* wi, T scale) noexcept {
    const usize lanes = hn::Lanes(d);
    if (k + lanes > l) return;

    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);
    const auto v_scale = hn::Set(d, scale);

    auto store_vec = [&](usize idx, hn::Vec<D> ur, hn::Vec<D> ui) noexcept {
        if constexpr (DstIsAoS) {
            if constexpr (!UnitScale) {
                ur = hn::Mul(ur, v_scale);
                ui = hn::Mul(ui, v_scale);
            }
            hn::StoreInterleaved2(ur, ui, d, reinterpret_cast<T*>(dst_aos + idx));
        } else {
            hn::StoreU(ur, d, dst_re + idx);
            hn::StoreU(ui, d, dst_im_opt + idx);
        }
    };

    switch (radix) {
        case 8:
            for (; k + lanes <= l; k += lanes) {
                const auto t0r = hn::LoadU(d, src_re + in0 + k);
                const auto t0i = hn::LoadU(d, src_im + in0 + k);
                hn::Vec<D> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + step_in + k), hn::LoadU(d, src_im + in0 + step_in + k),
                                     hn::LoadU(d, wr + k), hn::LoadU(d, wi + k), t1r, t1i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 2 * step_in + k), hn::LoadU(d, src_im + in0 + 2 * step_in + k),
                                     hn::LoadU(d, wr + l + k), hn::LoadU(d, wi + l + k), t2r, t2i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 3 * step_in + k), hn::LoadU(d, src_im + in0 + 3 * step_in + k),
                                     hn::LoadU(d, wr + 2 * l + k), hn::LoadU(d, wi + 2 * l + k), t3r, t3i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 4 * step_in + k), hn::LoadU(d, src_im + in0 + 4 * step_in + k),
                                     hn::LoadU(d, wr + 3 * l + k), hn::LoadU(d, wi + 3 * l + k), t4r, t4i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 5 * step_in + k), hn::LoadU(d, src_im + in0 + 5 * step_in + k),
                                     hn::LoadU(d, wr + 4 * l + k), hn::LoadU(d, wi + 4 * l + k), t5r, t5i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 6 * step_in + k), hn::LoadU(d, src_im + in0 + 6 * step_in + k),
                                     hn::LoadU(d, wr + 5 * l + k), hn::LoadU(d, wi + 5 * l + k), t6r, t6i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 7 * step_in + k), hn::LoadU(d, src_im + in0 + 7 * step_in + k),
                                     hn::LoadU(d, wr + 6 * l + k), hn::LoadU(d, wi + 6 * l + k), t7r, t7i);

                hn::Vec<D> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<D, Inverse>(d, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                    t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                    u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                    u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                store_vec(out0 + k, u0r, u0i);
                store_vec(out0 + l + k, u1r, u1i);
                store_vec(out0 + 2 * l + k, u2r, u2i);
                store_vec(out0 + 3 * l + k, u3r, u3i);
                store_vec(out0 + 4 * l + k, u4r, u4i);
                store_vec(out0 + 5 * l + k, u5r, u5i);
                store_vec(out0 + 6 * l + k, u6r, u6i);
                store_vec(out0 + 7 * l + k, u7r, u7i);
            }
            break;
        case 4:
            for (; k + lanes <= l; k += lanes) {
                const auto t0r = hn::LoadU(d, src_re + in0 + k);
                const auto t0i = hn::LoadU(d, src_im + in0 + k);
                hn::Vec<D> t1r, t1i, t2r, t2i, t3r, t3i;
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + step_in + k), hn::LoadU(d, src_im + in0 + step_in + k),
                                     hn::LoadU(d, wr + k), hn::LoadU(d, wi + k), t1r, t1i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 2 * step_in + k), hn::LoadU(d, src_im + in0 + 2 * step_in + k),
                                     hn::LoadU(d, wr + l + k), hn::LoadU(d, wi + l + k), t2r, t2i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 3 * step_in + k), hn::LoadU(d, src_im + in0 + 3 * step_in + k),
                                     hn::LoadU(d, wr + 2 * l + k), hn::LoadU(d, wi + 2 * l + k), t3r, t3i);

                hn::Vec<D> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                 u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                store_vec(out0 + k, u0r, u0i);
                store_vec(out0 + l + k, u1r, u1i);
                store_vec(out0 + 2 * l + k, u2r, u2i);
                store_vec(out0 + 3 * l + k, u3r, u3i);
            }
            break;
        case 2:
            for (; k + lanes <= l; k += lanes) {
                const auto t0r = hn::LoadU(d, src_re + in0 + k);
                const auto t0i = hn::LoadU(d, src_im + in0 + k);
                hn::Vec<D> t1r, t1i;
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + step_in + k), hn::LoadU(d, src_im + in0 + step_in + k),
                                     hn::LoadU(d, wr + k), hn::LoadU(d, wi + k), t1r, t1i);
                hn::Vec<D> u0r, u0i, u1r, u1i;
                bfly2_v(t0r, t0i, t1r, t1i, u0r, u0i, u1r, u1i);
                store_vec(out0 + k, u0r, u0i);
                store_vec(out0 + l + k, u1r, u1i);
            }
            break;
        case 3:
            for (; k + lanes <= l; k += lanes) {
                const auto t0r = hn::LoadU(d, src_re + in0 + k);
                const auto t0i = hn::LoadU(d, src_im + in0 + k);
                hn::Vec<D> t1r, t1i, t2r, t2i;
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + step_in + k), hn::LoadU(d, src_im + in0 + step_in + k),
                                     hn::LoadU(d, wr + k), hn::LoadU(d, wi + k), t1r, t1i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 2 * step_in + k), hn::LoadU(d, src_im + in0 + 2 * step_in + k),
                                     hn::LoadU(d, wr + l + k), hn::LoadU(d, wi + l + k), t2r, t2i);
                hn::Vec<D> u0r, u0i, u1r, u1i, u2r, u2i;
                bfly3_v<D, Inverse>(d, t0r, t0i, t1r, t1i, t2r, t2i, u0r, u0i, u1r, u1i, u2r, u2i);
                store_vec(out0 + k, u0r, u0i);
                store_vec(out0 + l + k, u1r, u1i);
                store_vec(out0 + 2 * l + k, u2r, u2i);
            }
            break;
        case 5:
            for (; k + lanes <= l; k += lanes) {
                const auto t0r = hn::LoadU(d, src_re + in0 + k);
                const auto t0i = hn::LoadU(d, src_im + in0 + k);
                hn::Vec<D> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + step_in + k), hn::LoadU(d, src_im + in0 + step_in + k),
                                     hn::LoadU(d, wr + k), hn::LoadU(d, wi + k), t1r, t1i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 2 * step_in + k), hn::LoadU(d, src_im + in0 + 2 * step_in + k),
                                     hn::LoadU(d, wr + l + k), hn::LoadU(d, wi + l + k), t2r, t2i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 3 * step_in + k), hn::LoadU(d, src_im + in0 + 3 * step_in + k),
                                     hn::LoadU(d, wr + 2 * l + k), hn::LoadU(d, wi + 2 * l + k), t3r, t3i);
                tw_mul_v<D, Inverse>(d, hn::LoadU(d, src_re + in0 + 4 * step_in + k), hn::LoadU(d, src_im + in0 + 4 * step_in + k),
                                     hn::LoadU(d, wr + 3 * l + k), hn::LoadU(d, wi + 3 * l + k), t4r, t4i);
                hn::Vec<D> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i;
                bfly5_v<D, Inverse>(d, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i,
                                    u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i);
                store_vec(out0 + k, u0r, u0i);
                store_vec(out0 + l + k, u1r, u1i);
                store_vec(out0 + 2 * l + k, u2r, u2i);
                store_vec(out0 + 3 * l + k, u3r, u3i);
                store_vec(out0 + 4 * l + k, u4r, u4i);
            }
            break;
        default:
            break;
    }
}

// Fast-path for `l == 4` (Stage 1 right after `radix == 4` Stage 0): hoists twiddles into SIMD registers ONCE!
template <typename T, bool Inverse, bool DstIsAoS, bool UnitScale>
bool try_stage_l4_fastpath(const T* src_re, const T* src_im,
                           void* dst_ptr, T* dst_im_opt,
                           const StockhamStage& st,
                           const T* wr, const T* wi, T scale) noexcept {
    const hn::CappedTag<T, 4> d4;
    if (st.l != 4 || hn::Lanes(d4) != 4) {
        return false;
    }
    const usize m = st.m;
    const usize step_in = m * 4;
    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);
    const auto v_scale = hn::Set(d4, scale);

    auto store4 = [&](usize idx, hn::Vec<decltype(d4)> ur, hn::Vec<decltype(d4)> ui) noexcept {
        if constexpr (DstIsAoS) {
            if constexpr (!UnitScale) {
                ur = hn::Mul(ur, v_scale);
                ui = hn::Mul(ui, v_scale);
            }
            hn::StoreInterleaved2(ur, ui, d4, reinterpret_cast<T*>(dst_aos + idx));
        } else {
            hn::StoreU(ur, d4, dst_re + idx);
            hn::StoreU(ui, d4, dst_im_opt + idx);
        }
    };

    if (st.radix == 4) {
        const auto w1r = hn::LoadU(d4, wr);
        const auto w1i = hn::LoadU(d4, wi);
        const auto w2r = hn::LoadU(d4, wr + 4);
        const auto w2i = hn::LoadU(d4, wi + 4);
        const auto w3r = hn::LoadU(d4, wr + 8);
        const auto w3i = hn::LoadU(d4, wi + 8);
        for (usize j = 0; j < m; ++j) {
            const usize in0 = j * 4;
            const usize out0 = j * 16;
            const auto t0r = hn::LoadU(d4, src_re + in0);
            const auto t0i = hn::LoadU(d4, src_im + in0);
            hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i;
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + step_in), hn::LoadU(d4, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 2 * step_in), hn::LoadU(d4, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 3 * step_in), hn::LoadU(d4, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
            hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
            bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
            store4(out0, u0r, u0i);
            store4(out0 + 4, u1r, u1i);
            store4(out0 + 8, u2r, u2i);
            store4(out0 + 12, u3r, u3i);
        }
        return true;
    }
    if (st.radix == 8) {
        const auto w1r = hn::LoadU(d4, wr);      const auto w1i = hn::LoadU(d4, wi);
        const auto w2r = hn::LoadU(d4, wr + 4);  const auto w2i = hn::LoadU(d4, wi + 4);
        const auto w3r = hn::LoadU(d4, wr + 8);  const auto w3i = hn::LoadU(d4, wi + 8);
        const auto w4r = hn::LoadU(d4, wr + 12); const auto w4i = hn::LoadU(d4, wi + 12);
        const auto w5r = hn::LoadU(d4, wr + 16); const auto w5i = hn::LoadU(d4, wi + 16);
        const auto w6r = hn::LoadU(d4, wr + 20); const auto w6i = hn::LoadU(d4, wi + 20);
        const auto w7r = hn::LoadU(d4, wr + 24); const auto w7i = hn::LoadU(d4, wi + 24);
        for (usize j = 0; j < m; ++j) {
            const usize in0 = j * 4;
            const usize out0 = j * 32;
            const auto t0r = hn::LoadU(d4, src_re + in0);
            const auto t0i = hn::LoadU(d4, src_im + in0);
            hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + step_in), hn::LoadU(d4, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 2 * step_in), hn::LoadU(d4, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 3 * step_in), hn::LoadU(d4, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 4 * step_in), hn::LoadU(d4, src_im + in0 + 4 * step_in), w4r, w4i, t4r, t4i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 5 * step_in), hn::LoadU(d4, src_im + in0 + 5 * step_in), w5r, w5i, t5r, t5i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 6 * step_in), hn::LoadU(d4, src_im + in0 + 6 * step_in), w6r, w6i, t6r, t6i);
            tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 7 * step_in), hn::LoadU(d4, src_im + in0 + 7 * step_in), w7r, w7i, t7r, t7i);
            hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
            bfly8_v<decltype(d4), Inverse>(d4, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                           t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                           u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                           u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
            store4(out0, u0r, u0i);
            store4(out0 + 4, u1r, u1i);
            store4(out0 + 8, u2r, u2i);
            store4(out0 + 12, u3r, u3i);
            store4(out0 + 16, u4r, u4i);
            store4(out0 + 20, u5r, u5i);
            store4(out0 + 24, u6r, u6i);
            store4(out0 + 28, u7r, u7i);
        }
        return true;
    }
    return false;
}

template <typename T, bool Inverse, bool DstIsAoS, bool UnitScale>
void hwy_stage_general(const T* src_re, const T* src_im,
                       void* dst_ptr, T* dst_im_opt,
                       const StockhamStage& st,
                       const T* tw_re_base, const T* tw_im_base,
                       T scale) noexcept {
    const usize l = st.l;
    if (l == 1) {
        portable::stockham_stage_general<T, Inverse, DstIsAoS>(src_re, src_im, dst_ptr, dst_im_opt, st, tw_re_base, tw_im_base, scale);
        return;
    }

    const T* wr = tw_re_base + st.tw_off;
    const T* wi = tw_im_base + st.tw_off;
    if (l == 4 && try_stage_l4_fastpath<T, Inverse, DstIsAoS, UnitScale>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale)) {
        return;
    }

    const usize m = st.m;
    const usize step_in = m * l;
    const u8 radix = st.radix;
    const hn::ScalableTag<T> d;
    const hn::CappedTag<T, 4> d4;
    const hn::CappedTag<T, 2> d2;
    const hn::CappedTag<T, 1> d1;

    for (usize j = 0; j < m; ++j) {
        const usize in0 = j * l;
        const usize out0 = (as<usize>(radix) * j) * l;
        usize k = 0;
        sweep_radix_chunk<decltype(d), T, Inverse, DstIsAoS, UnitScale>(
            d, k, l, in0, out0, step_in, radix, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        if (k < l && hn::Lanes(d4) < hn::Lanes(d)) {
            sweep_radix_chunk<decltype(d4), T, Inverse, DstIsAoS, UnitScale>(
                d4, k, l, in0, out0, step_in, radix, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
        if (k < l && hn::Lanes(d2) < hn::Lanes(d4)) {
            sweep_radix_chunk<decltype(d2), T, Inverse, DstIsAoS, UnitScale>(
                d2, k, l, in0, out0, step_in, radix, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
        if (k < l) {
            sweep_radix_chunk<decltype(d1), T, Inverse, DstIsAoS, UnitScale>(
                d1, k, l, in0, out0, step_in, radix, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
    }
}

// ============================================================================
// Multi-Stage Pipeline Orchestrators (AoS, AoS->SoA, SoA->AoS, SoA->SoA)
// ============================================================================

template <typename T, bool Inverse>
void hwy_exec_aos_dir(const Complex<T>* src, Complex<T>* dst,
                      const StockhamStage* stages, usize stage_count,
                      const T* tw_re, const T* tw_im,
                      T* scratch_base, usize skew_stride, T scale) noexcept {
    T* re0 = scratch_base;
    T* im0 = scratch_base + skew_stride;
    T* re1 = scratch_base + 2 * skew_stride;
    T* im1 = scratch_base + 3 * skew_stride;

    hwy_stage0<T, Inverse, true>(src, nullptr, re0, im0, stages[0].radix, stages[0].m);
    for (usize s = 1; s + 1 < stage_count; ++s) {
        hwy_stage_general<T, Inverse, false, true>(re0, im0, re1, im1, stages[s], tw_re, tw_im, T(1));
        T* tr = re0; re0 = re1; re1 = tr;
        T* ti = im0; im0 = im1; im1 = ti;
    }
    if (scale == T(1)) {
        hwy_stage_general<T, Inverse, true, true>(re0, im0, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, T(1));
    } else {
        hwy_stage_general<T, Inverse, true, false>(re0, im0, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, scale);
    }
}

template <typename T, bool Inverse>
void hwy_exec_aos_to_soa_dir(const Complex<T>* src, T* dst_re, T* dst_im,
                             const StockhamStage* stages, usize stage_count,
                             const T* tw_re, const T* tw_im,
                             T* tmp_re, T* tmp_im) noexcept {
    if (stage_count == 0) {
        dst_re[0] = src[0].re;
        dst_im[0] = src[0].im;
        return;
    }
    if (stage_count == 1) {
        hwy_stage0<T, Inverse, true>(src, nullptr, dst_re, dst_im, stages[0].radix, stages[0].m);
        return;
    }
    const bool odd_total = ((stage_count & 1) != 0);
    T* cur_re = odd_total ? dst_re : tmp_re;
    T* cur_im = odd_total ? dst_im : tmp_im;
    T* nxt_re = odd_total ? tmp_re : dst_re;
    T* nxt_im = odd_total ? tmp_im : dst_im;

    hwy_stage0<T, Inverse, true>(src, nullptr, cur_re, cur_im, stages[0].radix, stages[0].m);
    for (usize s = 1; s < stage_count; ++s) {
        hwy_stage_general<T, Inverse, false, true>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
}

template <typename T, bool Inverse>
void hwy_exec_soa_to_aos_dir(T* src_re, T* src_im, Complex<T>* dst,
                             const StockhamStage* stages, usize stage_count,
                             const T* tw_re, const T* tw_im,
                             T* tmp_re, T* tmp_im, T scale) noexcept {
    if (stage_count == 0) {
        dst[0] = Complex<T>(src_re[0] * scale, src_im[0] * scale);
        return;
    }
    if (stage_count == 1) {
        if (scale == T(1)) {
            hwy_stage_general<T, Inverse, true, true>(src_re, src_im, dst, nullptr, stages[0], tw_re, tw_im, T(1));
        } else {
            hwy_stage_general<T, Inverse, true, false>(src_re, src_im, dst, nullptr, stages[0], tw_re, tw_im, scale);
        }
        return;
    }
    T* cur_re = tmp_re;
    T* cur_im = tmp_im;
    T* nxt_re = src_re;
    T* nxt_im = src_im;

    hwy_stage0<T, Inverse, false>(src_re, src_im, cur_re, cur_im, stages[0].radix, stages[0].m);
    for (usize s = 1; s + 1 < stage_count; ++s) {
        hwy_stage_general<T, Inverse, false, true>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
    if (scale == T(1)) {
        hwy_stage_general<T, Inverse, true, true>(cur_re, cur_im, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, T(1));
    } else {
        hwy_stage_general<T, Inverse, true, false>(cur_re, cur_im, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, scale);
    }
}

template <typename T, bool Inverse>
void hwy_exec_soa_dir(T* io_re, T* io_im,
                      const StockhamStage* stages, usize stage_count,
                      const T* tw_re, const T* tw_im,
                      T* tmp_re, T* tmp_im) noexcept {
    if (stage_count == 0) return;
    T* cur_re = io_re;
    T* cur_im = io_im;
    T* nxt_re = tmp_re;
    T* nxt_im = tmp_im;

    hwy_stage0<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[0].radix, stages[0].m);
    cur_re = tmp_re; cur_im = tmp_im;
    nxt_re = io_re;  nxt_im = io_im;

    for (usize s = 1; s < stage_count; ++s) {
        hwy_stage_general<T, Inverse, false, true>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
    if (cur_re != io_re) {
        const usize n = stages[stage_count - 1].l * as<usize>(stages[stage_count - 1].radix);
        mem_copy(io_re, cur_re, n * sizeof(T));
        mem_copy(io_im, cur_im, n * sizeof(T));
    }
}

void StockhamExecAosF64(const c64* src, c64* dst,
                        const StockhamStage* stages, usize stage_count,
                        const f64* tw_re, const f64* tw_im,
                        f64* scratch_base, usize skew_stride,
                        FftDirection dir, f64 scale) {
    if (dir == FftDirection::Forward) {
        hwy_exec_aos_dir<f64, false>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    } else {
        hwy_exec_aos_dir<f64, true>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    }
}

void StockhamExecAosF32(const c32* src, c32* dst,
                        const StockhamStage* stages, usize stage_count,
                        const f32* tw_re, const f32* tw_im,
                        f32* scratch_base, usize skew_stride,
                        FftDirection dir, f32 scale) {
    if (dir == FftDirection::Forward) {
        hwy_exec_aos_dir<f32, false>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    } else {
        hwy_exec_aos_dir<f32, true>(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, scale);
    }
}

void StockhamExecAosToSoaF64(const c64* src, f64* dst_re, f64* dst_im,
                             const StockhamStage* stages, usize stage_count,
                             const f64* tw_re, const f64* tw_im,
                             f64* tmp_re, f64* tmp_im, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_exec_aos_to_soa_dir<f64, false>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    } else {
        hwy_exec_aos_to_soa_dir<f64, true>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    }
}

void StockhamExecAosToSoaF32(const c32* src, f32* dst_re, f32* dst_im,
                             const StockhamStage* stages, usize stage_count,
                             const f32* tw_re, const f32* tw_im,
                             f32* tmp_re, f32* tmp_im, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_exec_aos_to_soa_dir<f32, false>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    } else {
        hwy_exec_aos_to_soa_dir<f32, true>(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    }
}

void StockhamExecSoaToAosF64(f64* src_re, f64* src_im, c64* dst,
                             const StockhamStage* stages, usize stage_count,
                             const f64* tw_re, const f64* tw_im,
                             f64* tmp_re, f64* tmp_im, FftDirection dir, f64 scale) {
    if (dir == FftDirection::Forward) {
        hwy_exec_soa_to_aos_dir<f64, false>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, scale);
    } else {
        hwy_exec_soa_to_aos_dir<f64, true>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, scale);
    }
}

void StockhamExecSoaToAosF32(f32* src_re, f32* src_im, c32* dst,
                             const StockhamStage* stages, usize stage_count,
                             const f32* tw_re, const f32* tw_im,
                             f32* tmp_re, f32* tmp_im, FftDirection dir, f32 scale) {
    if (dir == FftDirection::Forward) {
        hwy_exec_soa_to_aos_dir<f32, false>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, scale);
    } else {
        hwy_exec_soa_to_aos_dir<f32, true>(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im, scale);
    }
}

void StockhamExecSoaF64(f64* io_re, f64* io_im,
                        const StockhamStage* stages, usize stage_count,
                        const f64* tw_re, const f64* tw_im,
                        f64* tmp_re, f64* tmp_im, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_exec_soa_dir<f64, false>(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    } else {
        hwy_exec_soa_dir<f64, true>(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    }
}

void StockhamExecSoaF32(f32* io_re, f32* io_im,
                        const StockhamStage* stages, usize stage_count,
                        const f32* tw_re, const f32* tw_im,
                        f32* tmp_re, f32* tmp_im, FftDirection dir) {
    if (dir == FftDirection::Forward) {
        hwy_exec_soa_dir<f32, false>(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    } else {
        hwy_exec_soa_dir<f32, true>(io_re, io_im, stages, stage_count, tw_re, tw_im, tmp_re, tmp_im);
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::fft::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::fft::detail {

HWY_EXPORT(StockhamExecAosF64);
HWY_EXPORT(StockhamExecAosF32);
HWY_EXPORT(StockhamExecAosToSoaF64);
HWY_EXPORT(StockhamExecAosToSoaF32);
HWY_EXPORT(StockhamExecSoaToAosF64);
HWY_EXPORT(StockhamExecSoaToAosF32);
HWY_EXPORT(StockhamExecSoaF64);
HWY_EXPORT(StockhamExecSoaF32);

void fft_small_codelet_f64(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void fft_small_codelet_f32(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept {
    portable::small_codelet(src, dst, n, dir, scale);
}

void stockham_exec_aos_f64(const c64* src, c64* dst,
                           const StockhamStage* stages, usize stage_count,
                           const f64* tw_re, const f64* tw_im,
                           f64* scratch_base, usize skew_stride,
                           FftDirection dir, f64 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosF64)(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
}

void stockham_exec_aos_f32(const c32* src, c32* dst,
                           const StockhamStage* stages, usize stage_count,
                           const f32* tw_re, const f32* tw_im,
                           f32* scratch_base, usize skew_stride,
                           FftDirection dir, f32 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosF32)(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
}

void stockham_exec_aos_to_soa_f64(const c64* src, f64* dst_re, f64* dst_im,
                                  const StockhamStage* stages, usize stage_count,
                                  const f64* tw_re, const f64* tw_im,
                                  f64* scratch_tmp_re, f64* scratch_tmp_im,
                                  FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosToSoaF64)(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_aos_to_soa_f32(const c32* src, f32* dst_re, f32* dst_im,
                                  const StockhamStage* stages, usize stage_count,
                                  const f32* tw_re, const f32* tw_im,
                                  f32* scratch_tmp_re, f32* scratch_tmp_im,
                                  FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosToSoaF32)(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_soa_to_aos_f64(f64* src_re, f64* src_im, c64* dst,
                                  const StockhamStage* stages, usize stage_count,
                                  const f64* tw_re, const f64* tw_im,
                                  f64* scratch_tmp_re, f64* scratch_tmp_im,
                                  FftDirection dir, f64 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaToAosF64)(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir, scale);
}

void stockham_exec_soa_to_aos_f32(f32* src_re, f32* src_im, c32* dst,
                                  const StockhamStage* stages, usize stage_count,
                                  const f32* tw_re, const f32* tw_im,
                                  f32* scratch_tmp_re, f32* scratch_tmp_im,
                                  FftDirection dir, f32 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaToAosF32)(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir, scale);
}

void stockham_exec_soa_f64(f64* io_re, f64* io_im,
                           const StockhamStage* stages, usize stage_count,
                           const f64* tw_re, const f64* tw_im,
                           f64* scratch_tmp_re, f64* scratch_tmp_im,
                           FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaF64)(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_soa_f32(f32* io_re, f32* io_im,
                           const StockhamStage* stages, usize stage_count,
                           const f32* tw_re, const f32* tw_im,
                           f32* scratch_tmp_re, f32* scratch_tmp_im,
                           FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaF32)(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

} // namespace keel::fft::detail

#endif // HWY_ONCE
