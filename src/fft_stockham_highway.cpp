// Standalone Highway SIMD TU for Stockham mixed-radix {2, 3, 4, 5, 7, 8} SoA butterflies.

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
// Vectorized Complex Twiddle & Radix-{2, 3, 4, 5, 7, 8} Butterflies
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
HWY_INLINE void bfly7_v(D d,
                        V t0r, V t0i, V t1r, V t1i, V t2r, V t2i, V t3r, V t3i,
                        V t4r, V t4i, V t5r, V t5i, V t6r, V t6i,
                        V& u0r, V& u0i, V& u1r, V& u1i, V& u2r, V& u2i, V& u3r, V& u3i,
                        V& u4r, V& u4i, V& u5r, V& u5i, V& u6r, V& u6i) noexcept {
    const V c1 = hn::Set(d, as<T>(kCos2Pi7));
    const V c2 = hn::Set(d, as<T>(kCos4Pi7));
    const V c3 = hn::Set(d, as<T>(kCos6Pi7));
    const V s1 = hn::Set(d, as<T>(kSin2Pi7));
    const V s2 = hn::Set(d, as<T>(kSin4Pi7));
    const V s3 = hn::Set(d, as<T>(kSin6Pi7));

    const V a1r = hn::Add(t1r, t6r), a1i = hn::Add(t1i, t6i);
    const V a2r = hn::Add(t2r, t5r), a2i = hn::Add(t2i, t5i);
    const V a3r = hn::Add(t3r, t4r), a3i = hn::Add(t3i, t4i);
    const V b1r = hn::Sub(t1r, t6r), b1i = hn::Sub(t1i, t6i);
    const V b2r = hn::Sub(t2r, t5r), b2i = hn::Sub(t2i, t5i);
    const V b3r = hn::Sub(t3r, t4r), b3i = hn::Sub(t3i, t4i);

    u0r = hn::Add(hn::Add(t0r, a1r), hn::Add(a2r, a3r));
    u0i = hn::Add(hn::Add(t0i, a1i), hn::Add(a2i, a3i));

    const V m1r = hn::MulAdd(c3, a3r, hn::MulAdd(c2, a2r, hn::MulAdd(c1, a1r, t0r)));
    const V m1i = hn::MulAdd(c3, a3i, hn::MulAdd(c2, a2i, hn::MulAdd(c1, a1i, t0i)));
    const V m2r = hn::MulAdd(c1, a3r, hn::MulAdd(c3, a2r, hn::MulAdd(c2, a1r, t0r)));
    const V m2i = hn::MulAdd(c1, a3i, hn::MulAdd(c3, a2i, hn::MulAdd(c2, a1i, t0i)));
    const V m3r = hn::MulAdd(c2, a3r, hn::MulAdd(c1, a2r, hn::MulAdd(c3, a1r, t0r)));
    const V m3i = hn::MulAdd(c2, a3i, hn::MulAdd(c1, a2i, hn::MulAdd(c3, a1i, t0i)));

    const V p1 = hn::MulAdd(s3, b3i, hn::MulAdd(s2, b2i, hn::Mul(s1, b1i)));
    const V q1 = hn::MulAdd(s3, b3r, hn::MulAdd(s2, b2r, hn::Mul(s1, b1r)));
    const V p2 = hn::NegMulAdd(s1, b3i, hn::NegMulAdd(s3, b2i, hn::Mul(s2, b1i)));
    const V q2 = hn::NegMulAdd(s1, b3r, hn::NegMulAdd(s3, b2r, hn::Mul(s2, b1r)));
    const V p3 = hn::MulAdd(s2, b3i, hn::NegMulAdd(s1, b2i, hn::Mul(s3, b1i)));
    const V q3 = hn::MulAdd(s2, b3r, hn::NegMulAdd(s1, b2r, hn::Mul(s3, b1r)));

    if constexpr (!Inverse) {
        u1r = hn::Add(m1r, p1); u1i = hn::Sub(m1i, q1);
        u6r = hn::Sub(m1r, p1); u6i = hn::Add(m1i, q1);
        u2r = hn::Add(m2r, p2); u2i = hn::Sub(m2i, q2);
        u5r = hn::Sub(m2r, p2); u5i = hn::Add(m2i, q2);
        u3r = hn::Add(m3r, p3); u3i = hn::Sub(m3i, q3);
        u4r = hn::Sub(m3r, p3); u4i = hn::Add(m3i, q3);
    } else {
        u1r = hn::Sub(m1r, p1); u1i = hn::Add(m1i, q1);
        u6r = hn::Add(m1r, p1); u6i = hn::Sub(m1i, q1);
        u2r = hn::Sub(m2r, p2); u2i = hn::Add(m2i, q2);
        u5r = hn::Add(m2r, p2); u5i = hn::Sub(m2i, q2);
        u3r = hn::Sub(m3r, p3); u3i = hn::Add(m3i, q3);
        u4r = hn::Add(m3r, p3); u4i = hn::Sub(m3i, q3);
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
// In-Register 128/256-bit Transpose Helpers for Codelets & Radix-8 Stage 0
// ============================================================================

#if HWY_MAX_BYTES >= 16
HWY_INLINE void transpose4x4_f32(hn::FixedTag<f32, 4> d4,
                                 hn::Vec<hn::FixedTag<f32, 4>> v0, hn::Vec<hn::FixedTag<f32, 4>> v1,
                                 hn::Vec<hn::FixedTag<f32, 4>> v2, hn::Vec<hn::FixedTag<f32, 4>> v3,
                                 hn::Vec<hn::FixedTag<f32, 4>>& r0, hn::Vec<hn::FixedTag<f32, 4>>& r1,
                                 hn::Vec<hn::FixedTag<f32, 4>>& r2, hn::Vec<hn::FixedTag<f32, 4>>& r3) noexcept {
    const hn::FixedTag<u64, 2> du64;
    const auto a0 = hn::InterleaveLower(d4, v0, v1);
    const auto a1 = hn::InterleaveUpper(d4, v0, v1);
    const auto a2 = hn::InterleaveLower(d4, v2, v3);
    const auto a3 = hn::InterleaveUpper(d4, v2, v3);
    r0 = hn::BitCast(d4, hn::InterleaveLower(du64, hn::BitCast(du64, a0), hn::BitCast(du64, a2)));
    r1 = hn::BitCast(d4, hn::InterleaveUpper(du64, hn::BitCast(du64, a0), hn::BitCast(du64, a2)));
    r2 = hn::BitCast(d4, hn::InterleaveLower(du64, hn::BitCast(du64, a1), hn::BitCast(du64, a3)));
    r3 = hn::BitCast(d4, hn::InterleaveUpper(du64, hn::BitCast(du64, a1), hn::BitCast(du64, a3)));
}

HWY_INLINE void transpose4x8_store_f32(hn::FixedTag<f32, 4> d4,
                                       hn::Vec<hn::FixedTag<f32, 4>> u0, hn::Vec<hn::FixedTag<f32, 4>> u1,
                                       hn::Vec<hn::FixedTag<f32, 4>> u2, hn::Vec<hn::FixedTag<f32, 4>> u3,
                                       hn::Vec<hn::FixedTag<f32, 4>> u4, hn::Vec<hn::FixedTag<f32, 4>> u5,
                                       hn::Vec<hn::FixedTag<f32, 4>> u6, hn::Vec<hn::FixedTag<f32, 4>> u7,
                                       f32* dst) noexcept {
    hn::Vec<hn::FixedTag<f32, 4>> r0, r1, r2, r3, s0, s1, s2, s3;
    transpose4x4_f32(d4, u0, u1, u2, u3, r0, r1, r2, r3);
    transpose4x4_f32(d4, u4, u5, u6, u7, s0, s1, s2, s3);
    hn::StoreU(r0, d4, dst + 0);  hn::StoreU(s0, d4, dst + 4);
    hn::StoreU(r1, d4, dst + 8);  hn::StoreU(s1, d4, dst + 12);
    hn::StoreU(r2, d4, dst + 16); hn::StoreU(s2, d4, dst + 20);
    hn::StoreU(r3, d4, dst + 24); hn::StoreU(s3, d4, dst + 28);
}
#endif

#if HWY_CAP_GE256
HWY_INLINE void transpose4x4_f64(hn::FixedTag<f64, 4> d4,
                                 hn::Vec<hn::FixedTag<f64, 4>> v0, hn::Vec<hn::FixedTag<f64, 4>> v1,
                                 hn::Vec<hn::FixedTag<f64, 4>> v2, hn::Vec<hn::FixedTag<f64, 4>> v3,
                                 hn::Vec<hn::FixedTag<f64, 4>>& r0, hn::Vec<hn::FixedTag<f64, 4>>& r1,
                                 hn::Vec<hn::FixedTag<f64, 4>>& r2, hn::Vec<hn::FixedTag<f64, 4>>& r3) noexcept {
    const auto l0 = hn::InterleaveLower(d4, v0, v1);
    const auto l1 = hn::InterleaveUpper(d4, v0, v1);
    const auto l2 = hn::InterleaveLower(d4, v2, v3);
    const auto l3 = hn::InterleaveUpper(d4, v2, v3);
    r0 = hn::ConcatLowerLower(d4, l2, l0);
    r1 = hn::ConcatLowerLower(d4, l3, l1);
    r2 = hn::ConcatUpperUpper(d4, l2, l0);
    r3 = hn::ConcatUpperUpper(d4, l3, l1);
}

HWY_INLINE void transpose4x8_store_f64(hn::FixedTag<f64, 4> d4,
                                       hn::Vec<hn::FixedTag<f64, 4>> u0, hn::Vec<hn::FixedTag<f64, 4>> u1,
                                       hn::Vec<hn::FixedTag<f64, 4>> u2, hn::Vec<hn::FixedTag<f64, 4>> u3,
                                       hn::Vec<hn::FixedTag<f64, 4>> u4, hn::Vec<hn::FixedTag<f64, 4>> u5,
                                       hn::Vec<hn::FixedTag<f64, 4>> u6, hn::Vec<hn::FixedTag<f64, 4>> u7,
                                       f64* dst) noexcept {
    const auto l0 = hn::InterleaveLower(d4, u0, u1);
    const auto l1 = hn::InterleaveUpper(d4, u0, u1);
    const auto l2 = hn::InterleaveLower(d4, u2, u3);
    const auto l3 = hn::InterleaveUpper(d4, u2, u3);

    const auto h0 = hn::InterleaveLower(d4, u4, u5);
    const auto h1 = hn::InterleaveUpper(d4, u4, u5);
    const auto h2 = hn::InterleaveLower(d4, u6, u7);
    const auto h3 = hn::InterleaveUpper(d4, u6, u7);

    hn::StoreU(hn::ConcatLowerLower(d4, l2, l0), d4, dst + 0);
    hn::StoreU(hn::ConcatLowerLower(d4, h2, h0), d4, dst + 4);
    hn::StoreU(hn::ConcatLowerLower(d4, l3, l1), d4, dst + 8);
    hn::StoreU(hn::ConcatLowerLower(d4, h3, h1), d4, dst + 12);
    hn::StoreU(hn::ConcatUpperUpper(d4, l2, l0), d4, dst + 16);
    hn::StoreU(hn::ConcatUpperUpper(d4, h2, h0), d4, dst + 20);
    hn::StoreU(hn::ConcatUpperUpper(d4, l3, l1), d4, dst + 24);
    hn::StoreU(hn::ConcatUpperUpper(d4, h3, h1), d4, dst + 28);
}

HWY_INLINE void transpose8x8_store_f32(hn::FixedTag<f32, 8> d8,
                                       hn::Vec<hn::FixedTag<f32, 8>> v0, hn::Vec<hn::FixedTag<f32, 8>> v1,
                                       hn::Vec<hn::FixedTag<f32, 8>> v2, hn::Vec<hn::FixedTag<f32, 8>> v3,
                                       hn::Vec<hn::FixedTag<f32, 8>> v4, hn::Vec<hn::FixedTag<f32, 8>> v5,
                                       hn::Vec<hn::FixedTag<f32, 8>> v6, hn::Vec<hn::FixedTag<f32, 8>> v7,
                                       f32* dst) noexcept {
    const hn::FixedTag<u64, 4> du64;
    const auto a0 = hn::InterleaveLower(d8, v0, v1);
    const auto a1 = hn::InterleaveUpper(d8, v0, v1);
    const auto a2 = hn::InterleaveLower(d8, v2, v3);
    const auto a3 = hn::InterleaveUpper(d8, v2, v3);
    const auto a4 = hn::InterleaveLower(d8, v4, v5);
    const auto a5 = hn::InterleaveUpper(d8, v4, v5);
    const auto a6 = hn::InterleaveLower(d8, v6, v7);
    const auto a7 = hn::InterleaveUpper(d8, v6, v7);

    const auto b0 = hn::BitCast(d8, hn::InterleaveLower(du64, hn::BitCast(du64, a0), hn::BitCast(du64, a2)));
    const auto b1 = hn::BitCast(d8, hn::InterleaveUpper(du64, hn::BitCast(du64, a0), hn::BitCast(du64, a2)));
    const auto b2 = hn::BitCast(d8, hn::InterleaveLower(du64, hn::BitCast(du64, a1), hn::BitCast(du64, a3)));
    const auto b3 = hn::BitCast(d8, hn::InterleaveUpper(du64, hn::BitCast(du64, a1), hn::BitCast(du64, a3)));
    const auto b4 = hn::BitCast(d8, hn::InterleaveLower(du64, hn::BitCast(du64, a4), hn::BitCast(du64, a6)));
    const auto b5 = hn::BitCast(d8, hn::InterleaveUpper(du64, hn::BitCast(du64, a4), hn::BitCast(du64, a6)));
    const auto b6 = hn::BitCast(d8, hn::InterleaveLower(du64, hn::BitCast(du64, a5), hn::BitCast(du64, a7)));
    const auto b7 = hn::BitCast(d8, hn::InterleaveUpper(du64, hn::BitCast(du64, a5), hn::BitCast(du64, a7)));

    hn::StoreU(hn::ConcatLowerLower(d8, b4, b0), d8, dst + 0);
    hn::StoreU(hn::ConcatLowerLower(d8, b5, b1), d8, dst + 8);
    hn::StoreU(hn::ConcatLowerLower(d8, b6, b2), d8, dst + 16);
    hn::StoreU(hn::ConcatLowerLower(d8, b7, b3), d8, dst + 24);
    hn::StoreU(hn::ConcatUpperUpper(d8, b4, b0), d8, dst + 32);
    hn::StoreU(hn::ConcatUpperUpper(d8, b5, b1), d8, dst + 40);
    hn::StoreU(hn::ConcatUpperUpper(d8, b6, b2), d8, dst + 48);
    hn::StoreU(hn::ConcatUpperUpper(d8, b7, b3), d8, dst + 56);
}
#endif

// ============================================================================
// Stage 0 (`l == 1`): Fused AoS/SoA Load -> Twiddle-Free Butterfly -> Interleaved SoA Store
// ============================================================================

template <typename T, bool Inverse, bool SrcIsAoS>
void hwy_stage0(const void* src_ptr, const T* src_im_opt,
                T* dst_re, T* dst_im, u8 radix, usize m) noexcept {
    const auto* src_aos = static_cast<const Complex<T>*>(src_ptr);
    const auto* src_re = static_cast<const T*>(src_ptr);

    usize j = 0;

#if HWY_CAP_GE256
    if (radix == 8) {
        if constexpr (IsSame<T, f64>) {
            const hn::FixedTag<f64, 4> d4;
            auto ld4 = [&](usize idx, hn::Vec<decltype(d4)>& xr, hn::Vec<decltype(d4)>& xi) noexcept {
                if constexpr (SrcIsAoS) {
                    hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src_aos + idx), xr, xi);
                } else {
                    xr = hn::LoadU(d4, src_re + idx);
                    xi = hn::LoadU(d4, src_im_opt + idx);
                }
            };
            for (; j + 4 <= m; j += 4) {
                hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d4)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld4(j, x0r, x0i);         ld4(m + j, x1r, x1i);
                ld4(2 * m + j, x2r, x2i); ld4(3 * m + j, x3r, x3i);
                ld4(4 * m + j, x4r, x4i); ld4(5 * m + j, x5r, x5i);
                ld4(6 * m + j, x6r, x6i); ld4(7 * m + j, x7r, x7i);

                hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d4)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d4), Inverse>(d4, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose4x8_store_f64(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, dst_re + 8 * j);
                transpose4x8_store_f64(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, dst_im + 8 * j);
            }
        } else {
            const hn::FixedTag<f32, 8> d8;
            auto ld8 = [&](usize idx, hn::Vec<decltype(d8)>& xr, hn::Vec<decltype(d8)>& xi) noexcept {
                if constexpr (SrcIsAoS) {
                    hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src_aos + idx), xr, xi);
                } else {
                    xr = hn::LoadU(d8, src_re + idx);
                    xi = hn::LoadU(d8, src_im_opt + idx);
                }
            };
            for (; j + 8 <= m; j += 8) {
                hn::Vec<decltype(d8)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d8)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld8(j, x0r, x0i);         ld8(m + j, x1r, x1i);
                ld8(2 * m + j, x2r, x2i); ld8(3 * m + j, x3r, x3i);
                ld8(4 * m + j, x4r, x4i); ld8(5 * m + j, x5r, x5i);
                ld8(6 * m + j, x6r, x6i); ld8(7 * m + j, x7r, x7i);

                hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d8)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d8), Inverse>(d8, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose8x8_store_f32(d8, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, dst_re + 8 * j);
                transpose8x8_store_f32(d8, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, dst_im + 8 * j);
            }
        }
    }
#endif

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
    } else if (radix == 5 || radix == 7) {
        const hn::CappedTag<T, 8> dc;
        const usize clanes = hn::Lanes(dc);
        alignas(64) T tr_re[7][8];
        alignas(64) T tr_im[7][8];
        auto ld_c = [&](usize idx, hn::Vec<decltype(dc)>& xr, hn::Vec<decltype(dc)>& xi) noexcept {
            if constexpr (SrcIsAoS) {
                hn::LoadInterleaved2(dc, reinterpret_cast<const T*>(src_aos + idx), xr, xi);
            } else {
                xr = hn::LoadU(dc, src_re + idx);
                xi = hn::LoadU(dc, src_im_opt + idx);
            }
        };
        if (radix == 5) {
            for (; j + clanes <= m; j += clanes) {
                hn::Vec<decltype(dc)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i;
                ld_c(j, x0r, x0i); ld_c(m + j, x1r, x1i); ld_c(2 * m + j, x2r, x2i);
                ld_c(3 * m + j, x3r, x3i); ld_c(4 * m + j, x4r, x4i);
                hn::Vec<decltype(dc)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i;
                bfly5_v<decltype(dc), Inverse>(dc, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i);
                hn::Store(u0r, dc, tr_re[0]); hn::Store(u0i, dc, tr_im[0]);
                hn::Store(u1r, dc, tr_re[1]); hn::Store(u1i, dc, tr_im[1]);
                hn::Store(u2r, dc, tr_re[2]); hn::Store(u2i, dc, tr_im[2]);
                hn::Store(u3r, dc, tr_re[3]); hn::Store(u3i, dc, tr_im[3]);
                hn::Store(u4r, dc, tr_re[4]); hn::Store(u4i, dc, tr_im[4]);
                for (usize lane = 0; lane < clanes; ++lane) {
                    const usize base = 5 * (j + lane);
                    for (usize q = 0; q < 5; ++q) {
                        dst_re[base + q] = tr_re[q][lane];
                        dst_im[base + q] = tr_im[q][lane];
                    }
                }
            }
        } else {
            for (; j + clanes <= m; j += clanes) {
                hn::Vec<decltype(dc)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i, x5r, x5i, x6r, x6i;
                ld_c(j, x0r, x0i); ld_c(m + j, x1r, x1i); ld_c(2 * m + j, x2r, x2i);
                ld_c(3 * m + j, x3r, x3i); ld_c(4 * m + j, x4r, x4i);
                ld_c(5 * m + j, x5r, x5i); ld_c(6 * m + j, x6r, x6i);
                hn::Vec<decltype(dc)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i;
                bfly7_v<decltype(dc), Inverse>(dc, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i, x5r, x5i, x6r, x6i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i);
                hn::Store(u0r, dc, tr_re[0]); hn::Store(u0i, dc, tr_im[0]);
                hn::Store(u1r, dc, tr_re[1]); hn::Store(u1i, dc, tr_im[1]);
                hn::Store(u2r, dc, tr_re[2]); hn::Store(u2i, dc, tr_im[2]);
                hn::Store(u3r, dc, tr_re[3]); hn::Store(u3i, dc, tr_im[3]);
                hn::Store(u4r, dc, tr_re[4]); hn::Store(u4i, dc, tr_im[4]);
                hn::Store(u5r, dc, tr_re[5]); hn::Store(u5i, dc, tr_im[5]);
                hn::Store(u6r, dc, tr_re[6]); hn::Store(u6i, dc, tr_im[6]);
                for (usize lane = 0; lane < clanes; ++lane) {
                    const usize base = 7 * (j + lane);
                    for (usize q = 0; q < 7; ++q) {
                        dst_re[base + q] = tr_re[q][lane];
                        dst_im[base + q] = tr_im[q][lane];
                    }
                }
            }
        }
    }

    if (j < m) {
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
            case 7:
                for (; j < m; ++j) {
                    T xr[7], xi[7], ur[7], ui[7];
                    for (usize p = 0; p < 7; ++p) load_one(p * m + j, xr[p], xi[p]);
                    portable::bfly7<T, Inverse>(xr[0], xi[0], xr[1], xi[1], xr[2], xi[2], xr[3], xi[3],
                                                xr[4], xi[4], xr[5], xi[5], xr[6], xi[6],
                                                ur[0], ui[0], ur[1], ui[1], ur[2], ui[2], ur[3], ui[3],
                                                ur[4], ui[4], ur[5], ui[5], ur[6], ui[6]);
                    for (usize q = 0; q < 7; ++q) {
                        dst_re[7 * j + q] = ur[q];
                        dst_im[7 * j + q] = ui[q];
                    }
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

template <class D, typename T, bool Inverse, bool DstIsAoS, bool UnitScale, u8 Radix>
HWY_INLINE void sweep_radix_fixed(D d, usize& k, usize l, usize in0, usize out0, usize step_in,
                                  const T* src_re, const T* src_im,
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

    if constexpr (Radix == 8) {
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
    } else if constexpr (Radix == 4) {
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
    } else if constexpr (Radix == 2) {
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
    } else if constexpr (Radix == 3) {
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
    } else if constexpr (Radix == 5) {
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
    } else if constexpr (Radix == 7) {
        for (; k + lanes <= l; k += lanes) {
            const auto t0r = hn::LoadU(d, src_re + in0 + k);
            const auto t0i = hn::LoadU(d, src_im + in0 + k);
            hn::Vec<D> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i;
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
            hn::Vec<D> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i;
            bfly7_v<D, Inverse>(d, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i,
                                u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i);
            store_vec(out0 + k, u0r, u0i);
            store_vec(out0 + l + k, u1r, u1i);
            store_vec(out0 + 2 * l + k, u2r, u2i);
            store_vec(out0 + 3 * l + k, u3r, u3i);
            store_vec(out0 + 4 * l + k, u4r, u4i);
            store_vec(out0 + 5 * l + k, u5r, u5i);
            store_vec(out0 + 6 * l + k, u6r, u6i);
        }
    }
}

// Fast-path for `l == 4`: pairs two `j` groups into 256-bit YMM on `f32` AVX2 and hoists twiddles into registers ONCE!
template <typename T, bool Inverse, bool DstIsAoS, bool UnitScale>
bool try_stage_l4_fastpath(const T* src_re, const T* src_im,
                           void* dst_ptr, T* dst_im_opt,
                           const StockhamStage& st,
                           const T* wr, const T* wi, T scale) noexcept {
    const hn::CappedTag<T, 4> d4;
    if (st.l != 4 || hn::Lanes(d4) != 4 || (st.radix != 4 && st.radix != 8)) {
        return false;
    }
    const usize m = st.m;
    const usize step_in = m * 4;
    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);

    usize j = 0;

#if HWY_CAP_GE256
    if constexpr (IsSame<T, f32>) {
        if (m >= 2) {
            const hn::FixedTag<f32, 8> d8;
            const hn::FixedTag<f32, 4> d4f;
            const auto v_scale8 = hn::Set(d8, scale);

            alignas(32) f32 wr_dup[7][8];
            alignas(32) f32 wi_dup[7][8];
            const usize np = as<usize>(st.radix - 1);
            for (usize p = 0; p < np; ++p) {
                for (usize k = 0; k < 4; ++k) {
                    wr_dup[p][k] = wr[p * 4 + k];
                    wr_dup[p][k + 4] = wr[p * 4 + k];
                    wi_dup[p][k] = wi[p * 4 + k];
                    wi_dup[p][k + 4] = wi[p * 4 + k];
                }
            }

            auto store_pair = [&](usize out0, usize out1, usize q_off,
                                  hn::Vec<decltype(d8)> ur, hn::Vec<decltype(d8)> ui) noexcept {
                if constexpr (DstIsAoS) {
                    if constexpr (!UnitScale) {
                        ur = hn::Mul(ur, v_scale8);
                        ui = hn::Mul(ui, v_scale8);
                    }
                    hn::StoreInterleaved2(hn::LowerHalf(d4f, ur), hn::LowerHalf(d4f, ui),
                                          d4f, reinterpret_cast<f32*>(dst_aos + out0 + q_off));
                    hn::StoreInterleaved2(hn::UpperHalf(d4f, ur), hn::UpperHalf(d4f, ui),
                                          d4f, reinterpret_cast<f32*>(dst_aos + out1 + q_off));
                } else {
                    hn::StoreU(hn::LowerHalf(d4f, ur), d4f, dst_re + out0 + q_off);
                    hn::StoreU(hn::LowerHalf(d4f, ui), d4f, dst_im_opt + out0 + q_off);
                    hn::StoreU(hn::UpperHalf(d4f, ur), d4f, dst_re + out1 + q_off);
                    hn::StoreU(hn::UpperHalf(d4f, ui), d4f, dst_im_opt + out1 + q_off);
                }
            };

            if (st.radix == 4) {
                const auto w1r = hn::Load(d8, wr_dup[0]), w1i = hn::Load(d8, wi_dup[0]);
                const auto w2r = hn::Load(d8, wr_dup[1]), w2i = hn::Load(d8, wi_dup[1]);
                const auto w3r = hn::Load(d8, wr_dup[2]), w3i = hn::Load(d8, wi_dup[2]);
                for (; j + 2 <= m; j += 2) {
                    const usize in0 = j * 4;
                    const usize out0 = j * 16;
                    const usize out1 = out0 + 16;
                    const auto t0r = hn::LoadU(d8, src_re + in0);
                    const auto t0i = hn::LoadU(d8, src_im + in0);
                    hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i;
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + step_in), hn::LoadU(d8, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 2 * step_in), hn::LoadU(d8, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 3 * step_in), hn::LoadU(d8, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
                    hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                    bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                    store_pair(out0, out1, 0, u0r, u0i);
                    store_pair(out0, out1, 4, u1r, u1i);
                    store_pair(out0, out1, 8, u2r, u2i);
                    store_pair(out0, out1, 12, u3r, u3i);
                }
            } else {
                const auto w1r = hn::Load(d8, wr_dup[0]), w1i = hn::Load(d8, wi_dup[0]);
                const auto w2r = hn::Load(d8, wr_dup[1]), w2i = hn::Load(d8, wi_dup[1]);
                const auto w3r = hn::Load(d8, wr_dup[2]), w3i = hn::Load(d8, wi_dup[2]);
                const auto w4r = hn::Load(d8, wr_dup[3]), w4i = hn::Load(d8, wi_dup[3]);
                const auto w5r = hn::Load(d8, wr_dup[4]), w5i = hn::Load(d8, wi_dup[4]);
                const auto w6r = hn::Load(d8, wr_dup[5]), w6i = hn::Load(d8, wi_dup[5]);
                const auto w7r = hn::Load(d8, wr_dup[6]), w7i = hn::Load(d8, wi_dup[6]);
                for (; j + 2 <= m; j += 2) {
                    const usize in0 = j * 4;
                    const usize out0 = j * 32;
                    const usize out1 = out0 + 32;
                    const auto t0r = hn::LoadU(d8, src_re + in0);
                    const auto t0i = hn::LoadU(d8, src_im + in0);
                    hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + step_in), hn::LoadU(d8, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 2 * step_in), hn::LoadU(d8, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 3 * step_in), hn::LoadU(d8, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 4 * step_in), hn::LoadU(d8, src_im + in0 + 4 * step_in), w4r, w4i, t4r, t4i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 5 * step_in), hn::LoadU(d8, src_im + in0 + 5 * step_in), w5r, w5i, t5r, t5i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 6 * step_in), hn::LoadU(d8, src_im + in0 + 6 * step_in), w6r, w6i, t6r, t6i);
                    tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 7 * step_in), hn::LoadU(d8, src_im + in0 + 7 * step_in), w7r, w7i, t7r, t7i);
                    hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                    bfly8_v<decltype(d8), Inverse>(d8, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                                   t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                                   u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                                   u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                    store_pair(out0, out1, 0, u0r, u0i);
                    store_pair(out0, out1, 4, u1r, u1i);
                    store_pair(out0, out1, 8, u2r, u2i);
                    store_pair(out0, out1, 12, u3r, u3i);
                    store_pair(out0, out1, 16, u4r, u4i);
                    store_pair(out0, out1, 20, u5r, u5i);
                    store_pair(out0, out1, 24, u6r, u6i);
                    store_pair(out0, out1, 28, u7r, u7i);
                }
            }
            if (j == m) return true;
        }
    }
#endif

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
        for (; j < m; ++j) {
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

    const auto w1r = hn::LoadU(d4, wr);      const auto w1i = hn::LoadU(d4, wi);
    const auto w2r = hn::LoadU(d4, wr + 4);  const auto w2i = hn::LoadU(d4, wi + 4);
    const auto w3r = hn::LoadU(d4, wr + 8);  const auto w3i = hn::LoadU(d4, wi + 8);
    const auto w4r = hn::LoadU(d4, wr + 12); const auto w4i = hn::LoadU(d4, wi + 12);
    const auto w5r = hn::LoadU(d4, wr + 16); const auto w5i = hn::LoadU(d4, wi + 16);
    const auto w6r = hn::LoadU(d4, wr + 20); const auto w6i = hn::LoadU(d4, wi + 20);
    const auto w7r = hn::LoadU(d4, wr + 24); const auto w7i = hn::LoadU(d4, wi + 24);
    for (; j < m; ++j) {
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

// Fast-path for `l == 8`: hoists all `(radix - 1)` twiddle vectors into YMM registers ONCE outside the `j` loop!
template <typename T, bool Inverse, bool DstIsAoS, bool UnitScale>
bool try_stage_l8_fastpath(const T* src_re, const T* src_im,
                           void* dst_ptr, T* dst_im_opt,
                           const StockhamStage& st,
                           const T* wr, const T* wi, T scale) noexcept {
#if HWY_CAP_GE256
    if (st.l != 8 || (st.radix != 4 && st.radix != 8)) {
        return false;
    }
    const usize m = st.m;
    const usize step_in = m * 8;
    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);

    if constexpr (IsSame<T, f32>) {
        const hn::FixedTag<f32, 8> d8;
        const auto v_scale = hn::Set(d8, scale);
        auto store8 = [&](usize idx, hn::Vec<decltype(d8)> ur, hn::Vec<decltype(d8)> ui) noexcept {
            if constexpr (DstIsAoS) {
                if constexpr (!UnitScale) {
                    ur = hn::Mul(ur, v_scale);
                    ui = hn::Mul(ui, v_scale);
                }
                hn::StoreInterleaved2(ur, ui, d8, reinterpret_cast<f32*>(dst_aos + idx));
            } else {
                hn::StoreU(ur, d8, dst_re + idx);
                hn::StoreU(ui, d8, dst_im_opt + idx);
            }
        };

        if (st.radix == 4) {
            const auto w1r = hn::LoadU(d8, wr),      w1i = hn::LoadU(d8, wi);
            const auto w2r = hn::LoadU(d8, wr + 8),  w2i = hn::LoadU(d8, wi + 8);
            const auto w3r = hn::LoadU(d8, wr + 16), w3i = hn::LoadU(d8, wi + 16);
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * 8;
                const usize out0 = j * 32;
                const auto t0r = hn::LoadU(d8, src_re + in0);
                const auto t0i = hn::LoadU(d8, src_im + in0);
                hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i;
                tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + step_in), hn::LoadU(d8, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
                tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 2 * step_in), hn::LoadU(d8, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
                tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 3 * step_in), hn::LoadU(d8, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
                hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                store8(out0, u0r, u0i);
                store8(out0 + 8, u1r, u1i);
                store8(out0 + 16, u2r, u2i);
                store8(out0 + 24, u3r, u3i);
            }
            return true;
        }

        const auto w1r = hn::LoadU(d8, wr),      w1i = hn::LoadU(d8, wi);
        const auto w2r = hn::LoadU(d8, wr + 8),  w2i = hn::LoadU(d8, wi + 8);
        const auto w3r = hn::LoadU(d8, wr + 16), w3i = hn::LoadU(d8, wi + 16);
        const auto w4r = hn::LoadU(d8, wr + 24), w4i = hn::LoadU(d8, wi + 24);
        const auto w5r = hn::LoadU(d8, wr + 32), w5i = hn::LoadU(d8, wi + 32);
        const auto w6r = hn::LoadU(d8, wr + 40), w6i = hn::LoadU(d8, wi + 40);
        const auto w7r = hn::LoadU(d8, wr + 48), w7i = hn::LoadU(d8, wi + 48);
        for (usize j = 0; j < m; ++j) {
            const usize in0 = j * 8;
            const usize out0 = j * 64;
            const auto t0r = hn::LoadU(d8, src_re + in0);
            const auto t0i = hn::LoadU(d8, src_im + in0);
            hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + step_in), hn::LoadU(d8, src_im + in0 + step_in), w1r, w1i, t1r, t1i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 2 * step_in), hn::LoadU(d8, src_im + in0 + 2 * step_in), w2r, w2i, t2r, t2i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 3 * step_in), hn::LoadU(d8, src_im + in0 + 3 * step_in), w3r, w3i, t3r, t3i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 4 * step_in), hn::LoadU(d8, src_im + in0 + 4 * step_in), w4r, w4i, t4r, t4i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 5 * step_in), hn::LoadU(d8, src_im + in0 + 5 * step_in), w5r, w5i, t5r, t5i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 6 * step_in), hn::LoadU(d8, src_im + in0 + 6 * step_in), w6r, w6i, t6r, t6i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, src_re + in0 + 7 * step_in), hn::LoadU(d8, src_im + in0 + 7 * step_in), w7r, w7i, t7r, t7i);
            hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
            bfly8_v<decltype(d8), Inverse>(d8, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                           t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                           u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                           u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
            store8(out0, u0r, u0i);
            store8(out0 + 8, u1r, u1i);
            store8(out0 + 16, u2r, u2i);
            store8(out0 + 24, u3r, u3i);
            store8(out0 + 32, u4r, u4i);
            store8(out0 + 40, u5r, u5i);
            store8(out0 + 48, u6r, u6i);
            store8(out0 + 56, u7r, u7i);
        }
        return true;
    } else {
        if (st.radix == 4) {
            const hn::FixedTag<f64, 4> d4;
            const auto v_scale = hn::Set(d4, scale);
            auto store4 = [&](usize idx, hn::Vec<decltype(d4)> ur, hn::Vec<decltype(d4)> ui) noexcept {
                if constexpr (DstIsAoS) {
                    if constexpr (!UnitScale) {
                        ur = hn::Mul(ur, v_scale);
                        ui = hn::Mul(ui, v_scale);
                    }
                    hn::StoreInterleaved2(ur, ui, d4, reinterpret_cast<f64*>(dst_aos + idx));
                } else {
                    hn::StoreU(ur, d4, dst_re + idx);
                    hn::StoreU(ui, d4, dst_im_opt + idx);
                }
            };
            const auto w1r_a = hn::LoadU(d4, wr),      w1i_a = hn::LoadU(d4, wi);
            const auto w1r_b = hn::LoadU(d4, wr + 4),  w1i_b = hn::LoadU(d4, wi + 4);
            const auto w2r_a = hn::LoadU(d4, wr + 8),  w2i_a = hn::LoadU(d4, wi + 8);
            const auto w2r_b = hn::LoadU(d4, wr + 12), w2i_b = hn::LoadU(d4, wi + 12);
            const auto w3r_a = hn::LoadU(d4, wr + 16), w3i_a = hn::LoadU(d4, wi + 16);
            const auto w3r_b = hn::LoadU(d4, wr + 20), w3i_b = hn::LoadU(d4, wi + 20);
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * 8;
                const usize out0 = j * 32;
                {
                    const auto t0r = hn::LoadU(d4, src_re + in0);
                    const auto t0i = hn::LoadU(d4, src_im + in0);
                    hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i;
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + step_in), hn::LoadU(d4, src_im + in0 + step_in), w1r_a, w1i_a, t1r, t1i);
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 2 * step_in), hn::LoadU(d4, src_im + in0 + 2 * step_in), w2r_a, w2i_a, t2r, t2i);
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 3 * step_in), hn::LoadU(d4, src_im + in0 + 3 * step_in), w3r_a, w3i_a, t3r, t3i);
                    hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                    bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                    store4(out0, u0r, u0i);
                    store4(out0 + 8, u1r, u1i);
                    store4(out0 + 16, u2r, u2i);
                    store4(out0 + 24, u3r, u3i);
                }
                {
                    const auto t0r = hn::LoadU(d4, src_re + in0 + 4);
                    const auto t0i = hn::LoadU(d4, src_im + in0 + 4);
                    hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i;
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + step_in + 4), hn::LoadU(d4, src_im + in0 + step_in + 4), w1r_b, w1i_b, t1r, t1i);
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 2 * step_in + 4), hn::LoadU(d4, src_im + in0 + 2 * step_in + 4), w2r_b, w2i_b, t2r, t2i);
                    tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, src_re + in0 + 3 * step_in + 4), hn::LoadU(d4, src_im + in0 + 3 * step_in + 4), w3r_b, w3i_b, t3r, t3i);
                    hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                    bfly4_v<Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                    store4(out0 + 4, u0r, u0i);
                    store4(out0 + 12, u1r, u1i);
                    store4(out0 + 20, u2r, u2i);
                    store4(out0 + 28, u3r, u3i);
                }
            }
            return true;
        }
        return false;
    }
#else
    (void)src_re; (void)src_im; (void)dst_ptr; (void)dst_im_opt;
    (void)st; (void)wr; (void)wi; (void)scale;
    return false;
#endif
}

template <typename T, bool Inverse, bool DstIsAoS, bool UnitScale, u8 Radix>
void hwy_stage_radix_body(const T* src_re, const T* src_im,
                          void* dst_ptr, T* dst_im_opt,
                          const StockhamStage& st,
                          const T* wr, const T* wi, T scale) noexcept {
    const usize l = st.l;
    const usize m = st.m;
    const usize step_in = m * l;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);

    // Fast unbranched path when `l` is a nonzero multiple of the widest SIMD vector width
    if (l >= lanes && (l & (lanes - 1)) == 0) {
        for (usize j = 0; j < m; ++j) {
            usize k = 0;
            sweep_radix_fixed<decltype(d), T, Inverse, DstIsAoS, UnitScale, Radix>(
                d, k, l, j * l, (as<usize>(Radix) * j) * l, step_in,
                src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
        return;
    }

    const hn::CappedTag<T, 4> d4;
    const hn::CappedTag<T, 2> d2;
    const hn::CappedTag<T, 1> d1;

    for (usize j = 0; j < m; ++j) {
        const usize in0 = j * l;
        const usize out0 = (as<usize>(Radix) * j) * l;
        usize k = 0;
        sweep_radix_fixed<decltype(d), T, Inverse, DstIsAoS, UnitScale, Radix>(
            d, k, l, in0, out0, step_in, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        if (k < l && hn::Lanes(d4) < lanes) {
            sweep_radix_fixed<decltype(d4), T, Inverse, DstIsAoS, UnitScale, Radix>(
                d4, k, l, in0, out0, step_in, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
        if (k < l && hn::Lanes(d2) < hn::Lanes(d4)) {
            sweep_radix_fixed<decltype(d2), T, Inverse, DstIsAoS, UnitScale, Radix>(
                d2, k, l, in0, out0, step_in, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
        if (k < l) {
            sweep_radix_fixed<decltype(d1), T, Inverse, DstIsAoS, UnitScale, Radix>(
                d1, k, l, in0, out0, step_in, src_re, src_im, dst_ptr, dst_im_opt, wr, wi, scale);
        }
    }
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
    if (l == 8 && try_stage_l8_fastpath<T, Inverse, DstIsAoS, UnitScale>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale)) {
        return;
    }

    switch (st.radix) {
        case 8: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 8>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        case 4: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 4>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        case 2: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 2>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        case 3: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 3>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        case 5: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 5>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        case 7: hwy_stage_radix_body<T, Inverse, DstIsAoS, UnitScale, 7>(src_re, src_im, dst_ptr, dst_im_opt, st, wr, wi, scale); break;
        default: break;
    }
}

// ============================================================================
// Direct SIMD Leaf Codelets (`N = 16, 32, 64`) & Fused Stage 0+1 (`8 x 8`)
// ============================================================================

template <typename T, bool Inverse>
void hwy_small_codelet_dir(const Complex<T>* src, Complex<T>* dst, usize n, T scale) noexcept {
#if HWY_CAP_GE256
    const bool apply_scale = (scale != T(1));
    if (n == 16) {
        const hn::FixedTag<T, 4> d4;
        const auto& tw = kCodeletTw<T>;
        const auto vs = hn::Set(d4, scale);

        hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 0), x0r, x0i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 4), x1r, x1i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 8), x2r, x2i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 12), x3r, x3i);

        hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
        bfly4_v<Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                         u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);

        hn::Vec<decltype(d4)> y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i;
        if constexpr (IsSame<T, f64>) {
            transpose4x4_f64(d4, u0r, u1r, u2r, u3r, y0r, y1r, y2r, y3r);
            transpose4x4_f64(d4, u0i, u1i, u2i, u3i, y0i, y1i, y2i, y3i);
        } else {
            transpose4x4_f32(d4, u0r, u1r, u2r, u3r, y0r, y1r, y2r, y3r);
            transpose4x4_f32(d4, u0i, u1i, u2i, u3i, y0i, y1i, y2i, y3i);
        }

        hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i;
        tw_mul_v<decltype(d4), Inverse>(d4, y1r, y1i, hn::Load(d4, tw.tw16_re[0]), hn::Load(d4, tw.tw16_im[0]), t1r, t1i);
        tw_mul_v<decltype(d4), Inverse>(d4, y2r, y2i, hn::Load(d4, tw.tw16_re[1]), hn::Load(d4, tw.tw16_im[1]), t2r, t2i);
        tw_mul_v<decltype(d4), Inverse>(d4, y3r, y3i, hn::Load(d4, tw.tw16_re[2]), hn::Load(d4, tw.tw16_im[2]), t3r, t3i);

        hn::Vec<decltype(d4)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
        bfly4_v<Inverse>(y0r, y0i, t1r, t1i, t2r, t2i, t3r, t3i,
                         z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i);
        if (apply_scale) {
            z0r = hn::Mul(z0r, vs); z0i = hn::Mul(z0i, vs);
            z1r = hn::Mul(z1r, vs); z1i = hn::Mul(z1i, vs);
            z2r = hn::Mul(z2r, vs); z2i = hn::Mul(z2i, vs);
            z3r = hn::Mul(z3r, vs); z3i = hn::Mul(z3i, vs);
        }
        hn::StoreInterleaved2(z0r, z0i, d4, reinterpret_cast<T*>(dst + 0));
        hn::StoreInterleaved2(z1r, z1i, d4, reinterpret_cast<T*>(dst + 4));
        hn::StoreInterleaved2(z2r, z2i, d4, reinterpret_cast<T*>(dst + 8));
        hn::StoreInterleaved2(z3r, z3i, d4, reinterpret_cast<T*>(dst + 12));
        return;
    }

    if (n == 32) {
        const hn::FixedTag<T, 4> d4;
        const auto& tw = kCodeletTw<T>;

        hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
        hn::Vec<decltype(d4)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 0),  x0r, x0i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 4),  x1r, x1i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 8),  x2r, x2i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 12), x3r, x3i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 16), x4r, x4i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 20), x5r, x5i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 24), x6r, x6i);
        hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src + 28), x7r, x7i);

        hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
        hn::Vec<decltype(d4)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
        bfly8_v<decltype(d4), Inverse>(d4, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                       x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                       u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                       u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);

        if constexpr (IsSame<T, f32>) {
            // 100% in-register `f32` `N = 32` (`4x4` x2 + `Combine` into 4 YMM vectors!)
            const hn::FixedTag<f32, 8> d8;
            const auto vs8 = hn::Set(d8, scale);
            hn::Vec<decltype(d4)> r0r, r1r, r2r, r3r, s0r, s1r, s2r, s3r;
            hn::Vec<decltype(d4)> r0i, r1i, r2i, r3i, s0i, s1i, s2i, s3i;
            transpose4x4_f32(d4, u0r, u1r, u2r, u3r, r0r, r1r, r2r, r3r);
            transpose4x4_f32(d4, u4r, u5r, u6r, u7r, s0r, s1r, s2r, s3r);
            transpose4x4_f32(d4, u0i, u1i, u2i, u3i, r0i, r1i, r2i, r3i);
            transpose4x4_f32(d4, u4i, u5i, u6i, u7i, s0i, s1i, s2i, s3i);

            const auto y0r = hn::Combine(d8, s0r, r0r), y0i = hn::Combine(d8, s0i, r0i);
            const auto y1r = hn::Combine(d8, s1r, r1r), y1i = hn::Combine(d8, s1i, r1i);
            const auto y2r = hn::Combine(d8, s2r, r2r), y2i = hn::Combine(d8, s2i, r2i);
            const auto y3r = hn::Combine(d8, s3r, r3r), y3i = hn::Combine(d8, s3i, r3i);

            hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i;
            tw_mul_v<decltype(d8), Inverse>(d8, y1r, y1i, hn::Load(d8, tw.tw32_re[0]), hn::Load(d8, tw.tw32_im[0]), t1r, t1i);
            tw_mul_v<decltype(d8), Inverse>(d8, y2r, y2i, hn::Load(d8, tw.tw32_re[1]), hn::Load(d8, tw.tw32_im[1]), t2r, t2i);
            tw_mul_v<decltype(d8), Inverse>(d8, y3r, y3i, hn::Load(d8, tw.tw32_re[2]), hn::Load(d8, tw.tw32_im[2]), t3r, t3i);

            hn::Vec<decltype(d8)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
            bfly4_v<Inverse>(y0r, y0i, t1r, t1i, t2r, t2i, t3r, t3i,
                             z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i);
            if (apply_scale) {
                z0r = hn::Mul(z0r, vs8); z0i = hn::Mul(z0i, vs8);
                z1r = hn::Mul(z1r, vs8); z1i = hn::Mul(z1i, vs8);
                z2r = hn::Mul(z2r, vs8); z2i = hn::Mul(z2i, vs8);
                z3r = hn::Mul(z3r, vs8); z3i = hn::Mul(z3i, vs8);
            }
            hn::StoreInterleaved2(z0r, z0i, d8, reinterpret_cast<f32*>(dst + 0));
            hn::StoreInterleaved2(z1r, z1i, d8, reinterpret_cast<f32*>(dst + 8));
            hn::StoreInterleaved2(z2r, z2i, d8, reinterpret_cast<f32*>(dst + 16));
            hn::StoreInterleaved2(z3r, z3i, d8, reinterpret_cast<f32*>(dst + 24));
        } else {
            alignas(64) f64 yr[32], yi[32];
            transpose4x8_store_f64(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, yr);
            transpose4x8_store_f64(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, yi);
            const auto vs4 = hn::Set(d4, scale);

            for (usize k = 0; k < 8; k += 4) {
                const auto y0r = hn::Load(d4, yr + k),      y0i = hn::Load(d4, yi + k);
                const auto y1r = hn::Load(d4, yr + 8 + k),  y1i = hn::Load(d4, yi + 8 + k);
                const auto y2r = hn::Load(d4, yr + 16 + k), y2i = hn::Load(d4, yi + 16 + k);
                const auto y3r = hn::Load(d4, yr + 24 + k), y3i = hn::Load(d4, yi + 24 + k);

                hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i;
                tw_mul_v<decltype(d4), Inverse>(d4, y1r, y1i, hn::LoadU(d4, tw.tw32_re[0] + k), hn::LoadU(d4, tw.tw32_im[0] + k), t1r, t1i);
                tw_mul_v<decltype(d4), Inverse>(d4, y2r, y2i, hn::LoadU(d4, tw.tw32_re[1] + k), hn::LoadU(d4, tw.tw32_im[1] + k), t2r, t2i);
                tw_mul_v<decltype(d4), Inverse>(d4, y3r, y3i, hn::LoadU(d4, tw.tw32_re[2] + k), hn::LoadU(d4, tw.tw32_im[2] + k), t3r, t3i);

                hn::Vec<decltype(d4)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
                bfly4_v<Inverse>(y0r, y0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                 z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i);
                if (apply_scale) {
                    z0r = hn::Mul(z0r, vs4); z0i = hn::Mul(z0i, vs4);
                    z1r = hn::Mul(z1r, vs4); z1i = hn::Mul(z1i, vs4);
                    z2r = hn::Mul(z2r, vs4); z2i = hn::Mul(z2i, vs4);
                    z3r = hn::Mul(z3r, vs4); z3i = hn::Mul(z3i, vs4);
                }
                hn::StoreInterleaved2(z0r, z0i, d4, reinterpret_cast<f64*>(dst + k));
                hn::StoreInterleaved2(z1r, z1i, d4, reinterpret_cast<f64*>(dst + 8 + k));
                hn::StoreInterleaved2(z2r, z2i, d4, reinterpret_cast<f64*>(dst + 16 + k));
                hn::StoreInterleaved2(z3r, z3i, d4, reinterpret_cast<f64*>(dst + 24 + k));
            }
        }
        return;
    }

    if (n == 64) {
        const auto& tw = kCodeletTw<T>;
        alignas(64) T yr[64], yi[64];

        if constexpr (IsSame<T, f32>) {
            const hn::FixedTag<f32, 8> d8;
            const auto vs8 = hn::Set(d8, scale);

            hn::Vec<decltype(d8)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
            hn::Vec<decltype(d8)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 0),  x0r, x0i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 8),  x1r, x1i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 16), x2r, x2i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 24), x3r, x3i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 32), x4r, x4i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 40), x5r, x5i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 48), x6r, x6i);
            hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src + 56), x7r, x7i);

            hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
            hn::Vec<decltype(d8)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
            bfly8_v<decltype(d8), Inverse>(d8, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                           x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                           u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                           u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
            transpose8x8_store_f32(d8, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, yr);
            transpose8x8_store_f32(d8, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, yi);

            const auto t0r = hn::Load(d8, yr + 0), t0i = hn::Load(d8, yi + 0);
            hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 8),  hn::Load(d8, yi + 8),  hn::Load(d8, tw.tw64_re[0]), hn::Load(d8, tw.tw64_im[0]), t1r, t1i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 16), hn::Load(d8, yi + 16), hn::Load(d8, tw.tw64_re[1]), hn::Load(d8, tw.tw64_im[1]), t2r, t2i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 24), hn::Load(d8, yi + 24), hn::Load(d8, tw.tw64_re[2]), hn::Load(d8, tw.tw64_im[2]), t3r, t3i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 32), hn::Load(d8, yi + 32), hn::Load(d8, tw.tw64_re[3]), hn::Load(d8, tw.tw64_im[3]), t4r, t4i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 40), hn::Load(d8, yi + 40), hn::Load(d8, tw.tw64_re[4]), hn::Load(d8, tw.tw64_im[4]), t5r, t5i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 48), hn::Load(d8, yi + 48), hn::Load(d8, tw.tw64_re[5]), hn::Load(d8, tw.tw64_im[5]), t6r, t6i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::Load(d8, yr + 56), hn::Load(d8, yi + 56), hn::Load(d8, tw.tw64_re[6]), hn::Load(d8, tw.tw64_im[6]), t7r, t7i);

            hn::Vec<decltype(d8)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
            hn::Vec<decltype(d8)> z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i;
            bfly8_v<decltype(d8), Inverse>(d8, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                           t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                           z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i,
                                           z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i);
            if (apply_scale) {
                z0r = hn::Mul(z0r, vs8); z0i = hn::Mul(z0i, vs8);
                z1r = hn::Mul(z1r, vs8); z1i = hn::Mul(z1i, vs8);
                z2r = hn::Mul(z2r, vs8); z2i = hn::Mul(z2i, vs8);
                z3r = hn::Mul(z3r, vs8); z3i = hn::Mul(z3i, vs8);
                z4r = hn::Mul(z4r, vs8); z4i = hn::Mul(z4i, vs8);
                z5r = hn::Mul(z5r, vs8); z5i = hn::Mul(z5i, vs8);
                z6r = hn::Mul(z6r, vs8); z6i = hn::Mul(z6i, vs8);
                z7r = hn::Mul(z7r, vs8); z7i = hn::Mul(z7i, vs8);
            }
            hn::StoreInterleaved2(z0r, z0i, d8, reinterpret_cast<f32*>(dst + 0));
            hn::StoreInterleaved2(z1r, z1i, d8, reinterpret_cast<f32*>(dst + 8));
            hn::StoreInterleaved2(z2r, z2i, d8, reinterpret_cast<f32*>(dst + 16));
            hn::StoreInterleaved2(z3r, z3i, d8, reinterpret_cast<f32*>(dst + 24));
            hn::StoreInterleaved2(z4r, z4i, d8, reinterpret_cast<f32*>(dst + 32));
            hn::StoreInterleaved2(z5r, z5i, d8, reinterpret_cast<f32*>(dst + 40));
            hn::StoreInterleaved2(z6r, z6i, d8, reinterpret_cast<f32*>(dst + 48));
            hn::StoreInterleaved2(z7r, z7i, d8, reinterpret_cast<f32*>(dst + 56));
        } else {
            const hn::FixedTag<f64, 4> d4;
            const auto vs4 = hn::Set(d4, scale);

            for (usize j = 0; j < 8; j += 4) {
                hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d4)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + j),      x0r, x0i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 8 + j),  x1r, x1i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 16 + j), x2r, x2i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 24 + j), x3r, x3i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 32 + j), x4r, x4i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 40 + j), x5r, x5i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 48 + j), x6r, x6i);
                hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src + 56 + j), x7r, x7i);

                hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d4)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d4), Inverse>(d4, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose4x8_store_f64(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, yr + 8 * j);
                transpose4x8_store_f64(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, yi + 8 * j);
            }

            for (usize k = 0; k < 8; k += 4) {
                const auto t0r = hn::Load(d4, yr + k), t0i = hn::Load(d4, yi + k);
                hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 8 + k),  hn::Load(d4, yi + 8 + k),  hn::LoadU(d4, tw.tw64_re[0] + k), hn::LoadU(d4, tw.tw64_im[0] + k), t1r, t1i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 16 + k), hn::Load(d4, yi + 16 + k), hn::LoadU(d4, tw.tw64_re[1] + k), hn::LoadU(d4, tw.tw64_im[1] + k), t2r, t2i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 24 + k), hn::Load(d4, yi + 24 + k), hn::LoadU(d4, tw.tw64_re[2] + k), hn::LoadU(d4, tw.tw64_im[2] + k), t3r, t3i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 32 + k), hn::Load(d4, yi + 32 + k), hn::LoadU(d4, tw.tw64_re[3] + k), hn::LoadU(d4, tw.tw64_im[3] + k), t4r, t4i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 40 + k), hn::Load(d4, yi + 40 + k), hn::LoadU(d4, tw.tw64_re[4] + k), hn::LoadU(d4, tw.tw64_im[4] + k), t5r, t5i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 48 + k), hn::Load(d4, yi + 48 + k), hn::LoadU(d4, tw.tw64_re[5] + k), hn::LoadU(d4, tw.tw64_im[5] + k), t6r, t6i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::Load(d4, yr + 56 + k), hn::Load(d4, yi + 56 + k), hn::LoadU(d4, tw.tw64_re[6] + k), hn::LoadU(d4, tw.tw64_im[6] + k), t7r, t7i);

                hn::Vec<decltype(d4)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
                hn::Vec<decltype(d4)> z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i;
                bfly8_v<decltype(d4), Inverse>(d4, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                               t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                               z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i,
                                               z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i);
                if (apply_scale) {
                    z0r = hn::Mul(z0r, vs4); z0i = hn::Mul(z0i, vs4);
                    z1r = hn::Mul(z1r, vs4); z1i = hn::Mul(z1i, vs4);
                    z2r = hn::Mul(z2r, vs4); z2i = hn::Mul(z2i, vs4);
                    z3r = hn::Mul(z3r, vs4); z3i = hn::Mul(z3i, vs4);
                    z4r = hn::Mul(z4r, vs4); z4i = hn::Mul(z4i, vs4);
                    z5r = hn::Mul(z5r, vs4); z5i = hn::Mul(z5i, vs4);
                    z6r = hn::Mul(z6r, vs4); z6i = hn::Mul(z6i, vs4);
                    z7r = hn::Mul(z7r, vs4); z7i = hn::Mul(z7i, vs4);
                }
                hn::StoreInterleaved2(z0r, z0i, d4, reinterpret_cast<f64*>(dst + k));
                hn::StoreInterleaved2(z1r, z1i, d4, reinterpret_cast<f64*>(dst + 8 + k));
                hn::StoreInterleaved2(z2r, z2i, d4, reinterpret_cast<f64*>(dst + 16 + k));
                hn::StoreInterleaved2(z3r, z3i, d4, reinterpret_cast<f64*>(dst + 24 + k));
                hn::StoreInterleaved2(z4r, z4i, d4, reinterpret_cast<f64*>(dst + 32 + k));
                hn::StoreInterleaved2(z5r, z5i, d4, reinterpret_cast<f64*>(dst + 40 + k));
                hn::StoreInterleaved2(z6r, z6i, d4, reinterpret_cast<f64*>(dst + 48 + k));
                hn::StoreInterleaved2(z7r, z7i, d4, reinterpret_cast<f64*>(dst + 56 + k));
            }
        }
        return;
    }
#endif
    portable::small_codelet_dir<T, Inverse>(src, dst, n, scale);
}

// Fuses Stockham Stage 0 (`r0 = 8, l0 = 1, m0 = 8*M`) + Stage 1 (`r1 = 8, l1 = 8, m1 = M`)
// inside a cache-skewed L1 stack buffer for `64 <= N <= 8192` (`f32`) / `4096` (`f64`), eliminating an entire memory pass!
template <typename T, bool Inverse, bool SrcIsAoS, bool DstIsAoS>
bool try_hwy_stage01_radix64(const void* src_ptr, const T* src_im_opt,
                             void* dst_ptr, T* dst_im_opt,
                             const StockhamStage* stages, usize stage_count,
                             T scale) noexcept {
#if HWY_CAP_GE256
    if constexpr (!IsSame<T, f32>) {
        (void)src_ptr; (void)src_im_opt; (void)dst_ptr; (void)dst_im_opt;
        (void)stages; (void)stage_count; (void)scale;
        return false;
    } else {
    if (stage_count < 2 || stages[0].radix != 8 || stages[1].radix != 8) {
        return false;
    }
    const usize m1 = stages[1].m;
    constexpr usize kMaxM1 = 64;
    if (m1 == 0 || m1 > kMaxM1) {
        return false;
    }
    const usize m0 = 8 * m1;
    const auto* src_aos = static_cast<const Complex<T>*>(src_ptr);
    const auto* src_re = static_cast<const T*>(src_ptr);
    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);
    const auto& tw = kCodeletTw<T>;
    const bool apply_scale = DstIsAoS && (scale != T(1));

    // Add +8 elements of cache-line skew per row so `buf_re[q]` and `buf_im[q]` never alias modulo 4096 B in L1D!
    constexpr usize kBufStride = (IsSame<T, f64> ? usize{32} : usize{64}) + 8;

    auto run_col_stage1 = [&](const T (*br)[kBufStride], const T (*bi)[kBufStride], usize b, usize col) noexcept {
        const usize off = 8 * b;
        const usize out_base = 64 * col;
        if constexpr (IsSame<T, f32>) {
            const hn::FixedTag<f32, 8> d8;
            const auto vs = hn::Set(d8, scale);
            const auto t0r = hn::LoadU(d8, br[0] + off), t0i = hn::LoadU(d8, bi[0] + off);
            hn::Vec<decltype(d8)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[1] + off), hn::LoadU(d8, bi[1] + off), hn::Load(d8, tw.tw64_re[0]), hn::Load(d8, tw.tw64_im[0]), t1r, t1i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[2] + off), hn::LoadU(d8, bi[2] + off), hn::Load(d8, tw.tw64_re[1]), hn::Load(d8, tw.tw64_im[1]), t2r, t2i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[3] + off), hn::LoadU(d8, bi[3] + off), hn::Load(d8, tw.tw64_re[2]), hn::Load(d8, tw.tw64_im[2]), t3r, t3i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[4] + off), hn::LoadU(d8, bi[4] + off), hn::Load(d8, tw.tw64_re[3]), hn::Load(d8, tw.tw64_im[3]), t4r, t4i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[5] + off), hn::LoadU(d8, bi[5] + off), hn::Load(d8, tw.tw64_re[4]), hn::Load(d8, tw.tw64_im[4]), t5r, t5i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[6] + off), hn::LoadU(d8, bi[6] + off), hn::Load(d8, tw.tw64_re[5]), hn::Load(d8, tw.tw64_im[5]), t6r, t6i);
            tw_mul_v<decltype(d8), Inverse>(d8, hn::LoadU(d8, br[7] + off), hn::LoadU(d8, bi[7] + off), hn::Load(d8, tw.tw64_re[6]), hn::Load(d8, tw.tw64_im[6]), t7r, t7i);

            hn::Vec<decltype(d8)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
            hn::Vec<decltype(d8)> z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i;
            bfly8_v<decltype(d8), Inverse>(d8, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                           t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                           z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i,
                                           z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i);
            if constexpr (DstIsAoS) {
                if (apply_scale) {
                    z0r = hn::Mul(z0r, vs); z0i = hn::Mul(z0i, vs);
                    z1r = hn::Mul(z1r, vs); z1i = hn::Mul(z1i, vs);
                    z2r = hn::Mul(z2r, vs); z2i = hn::Mul(z2i, vs);
                    z3r = hn::Mul(z3r, vs); z3i = hn::Mul(z3i, vs);
                    z4r = hn::Mul(z4r, vs); z4i = hn::Mul(z4i, vs);
                    z5r = hn::Mul(z5r, vs); z5i = hn::Mul(z5i, vs);
                    z6r = hn::Mul(z6r, vs); z6i = hn::Mul(z6i, vs);
                    z7r = hn::Mul(z7r, vs); z7i = hn::Mul(z7i, vs);
                }
                hn::StoreInterleaved2(z0r, z0i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 0));
                hn::StoreInterleaved2(z1r, z1i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 8));
                hn::StoreInterleaved2(z2r, z2i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 16));
                hn::StoreInterleaved2(z3r, z3i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 24));
                hn::StoreInterleaved2(z4r, z4i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 32));
                hn::StoreInterleaved2(z5r, z5i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 40));
                hn::StoreInterleaved2(z6r, z6i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 48));
                hn::StoreInterleaved2(z7r, z7i, d8, reinterpret_cast<f32*>(dst_aos + out_base + 56));
            } else {
                hn::StoreU(z0r, d8, dst_re + out_base + 0);      hn::StoreU(z0i, d8, dst_im_opt + out_base + 0);
                hn::StoreU(z1r, d8, dst_re + out_base + 8);      hn::StoreU(z1i, d8, dst_im_opt + out_base + 8);
                hn::StoreU(z2r, d8, dst_re + out_base + 16);     hn::StoreU(z2i, d8, dst_im_opt + out_base + 16);
                hn::StoreU(z3r, d8, dst_re + out_base + 24);     hn::StoreU(z3i, d8, dst_im_opt + out_base + 24);
                hn::StoreU(z4r, d8, dst_re + out_base + 32);     hn::StoreU(z4i, d8, dst_im_opt + out_base + 32);
                hn::StoreU(z5r, d8, dst_re + out_base + 40);     hn::StoreU(z5i, d8, dst_im_opt + out_base + 40);
                hn::StoreU(z6r, d8, dst_re + out_base + 48);     hn::StoreU(z6i, d8, dst_im_opt + out_base + 48);
                hn::StoreU(z7r, d8, dst_re + out_base + 56);     hn::StoreU(z7i, d8, dst_im_opt + out_base + 56);
            }
        } else {
            const hn::FixedTag<f64, 4> d4;
            const auto vs = hn::Set(d4, scale);
            for (usize k = 0; k < 8; k += 4) {
                const auto t0r = hn::LoadU(d4, br[0] + off + k), t0i = hn::LoadU(d4, bi[0] + off + k);
                hn::Vec<decltype(d4)> t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i;
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[1] + off + k), hn::LoadU(d4, bi[1] + off + k), hn::LoadU(d4, tw.tw64_re[0] + k), hn::LoadU(d4, tw.tw64_im[0] + k), t1r, t1i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[2] + off + k), hn::LoadU(d4, bi[2] + off + k), hn::LoadU(d4, tw.tw64_re[1] + k), hn::LoadU(d4, tw.tw64_im[1] + k), t2r, t2i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[3] + off + k), hn::LoadU(d4, bi[3] + off + k), hn::LoadU(d4, tw.tw64_re[2] + k), hn::LoadU(d4, tw.tw64_im[2] + k), t3r, t3i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[4] + off + k), hn::LoadU(d4, bi[4] + off + k), hn::LoadU(d4, tw.tw64_re[3] + k), hn::LoadU(d4, tw.tw64_im[3] + k), t4r, t4i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[5] + off + k), hn::LoadU(d4, bi[5] + off + k), hn::LoadU(d4, tw.tw64_re[4] + k), hn::LoadU(d4, tw.tw64_im[4] + k), t5r, t5i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[6] + off + k), hn::LoadU(d4, bi[6] + off + k), hn::LoadU(d4, tw.tw64_re[5] + k), hn::LoadU(d4, tw.tw64_im[5] + k), t6r, t6i);
                tw_mul_v<decltype(d4), Inverse>(d4, hn::LoadU(d4, br[7] + off + k), hn::LoadU(d4, bi[7] + off + k), hn::LoadU(d4, tw.tw64_re[6] + k), hn::LoadU(d4, tw.tw64_im[6] + k), t7r, t7i);

                hn::Vec<decltype(d4)> z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i;
                hn::Vec<decltype(d4)> z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i;
                bfly8_v<decltype(d4), Inverse>(d4, t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                               t4r, t4i, t5r, t5i, t6r, t6i, t7r, t7i,
                                               z0r, z0i, z1r, z1i, z2r, z2i, z3r, z3i,
                                               z4r, z4i, z5r, z5i, z6r, z6i, z7r, z7i);
                if constexpr (DstIsAoS) {
                    if (apply_scale) {
                        z0r = hn::Mul(z0r, vs); z0i = hn::Mul(z0i, vs);
                        z1r = hn::Mul(z1r, vs); z1i = hn::Mul(z1i, vs);
                        z2r = hn::Mul(z2r, vs); z2i = hn::Mul(z2i, vs);
                        z3r = hn::Mul(z3r, vs); z3i = hn::Mul(z3i, vs);
                        z4r = hn::Mul(z4r, vs); z4i = hn::Mul(z4i, vs);
                        z5r = hn::Mul(z5r, vs); z5i = hn::Mul(z5i, vs);
                        z6r = hn::Mul(z6r, vs); z6i = hn::Mul(z6i, vs);
                        z7r = hn::Mul(z7r, vs); z7i = hn::Mul(z7i, vs);
                    }
                    hn::StoreInterleaved2(z0r, z0i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 0 + k));
                    hn::StoreInterleaved2(z1r, z1i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 8 + k));
                    hn::StoreInterleaved2(z2r, z2i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 16 + k));
                    hn::StoreInterleaved2(z3r, z3i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 24 + k));
                    hn::StoreInterleaved2(z4r, z4i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 32 + k));
                    hn::StoreInterleaved2(z5r, z5i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 40 + k));
                    hn::StoreInterleaved2(z6r, z6i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 48 + k));
                    hn::StoreInterleaved2(z7r, z7i, d4, reinterpret_cast<f64*>(dst_aos + out_base + 56 + k));
                } else {
                    hn::StoreU(z0r, d4, dst_re + out_base + 0 + k);      hn::StoreU(z0i, d4, dst_im_opt + out_base + 0 + k);
                    hn::StoreU(z1r, d4, dst_re + out_base + 8 + k);      hn::StoreU(z1i, d4, dst_im_opt + out_base + 8 + k);
                    hn::StoreU(z2r, d4, dst_re + out_base + 16 + k);     hn::StoreU(z2i, d4, dst_im_opt + out_base + 16 + k);
                    hn::StoreU(z3r, d4, dst_re + out_base + 24 + k);     hn::StoreU(z3i, d4, dst_im_opt + out_base + 24 + k);
                    hn::StoreU(z4r, d4, dst_re + out_base + 32 + k);     hn::StoreU(z4i, d4, dst_im_opt + out_base + 32 + k);
                    hn::StoreU(z5r, d4, dst_re + out_base + 40 + k);     hn::StoreU(z5i, d4, dst_im_opt + out_base + 40 + k);
                    hn::StoreU(z6r, d4, dst_re + out_base + 48 + k);     hn::StoreU(z6i, d4, dst_im_opt + out_base + 48 + k);
                    hn::StoreU(z7r, d4, dst_re + out_base + 56 + k);     hn::StoreU(z7i, d4, dst_im_opt + out_base + 56 + k);
                }
            }
        }
    };

    alignas(64) T buf_re[8][kBufStride];
    alignas(64) T buf_im[8][kBufStride];
    usize j1 = 0;

    if constexpr (IsSame<T, f32>) {
        const hn::FixedTag<f32, 8> d8;
        auto ld8 = [&](usize idx, hn::Vec<decltype(d8)>& xr, hn::Vec<decltype(d8)>& xi) noexcept {
            if constexpr (SrcIsAoS) {
                hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src_aos + idx), xr, xi);
            } else {
                xr = hn::LoadU(d8, src_re + idx);
                xi = hn::LoadU(d8, src_im_opt + idx);
            }
        };
        for (; j1 + 8 <= m1; j1 += 8) {
            for (usize q = 0; q < 8; ++q) {
                const usize j = q * m1 + j1;
                hn::Vec<decltype(d8)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d8)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld8(j, x0r, x0i);          ld8(m0 + j, x1r, x1i);
                ld8(2 * m0 + j, x2r, x2i); ld8(3 * m0 + j, x3r, x3i);
                ld8(4 * m0 + j, x4r, x4i); ld8(5 * m0 + j, x5r, x5i);
                ld8(6 * m0 + j, x6r, x6i); ld8(7 * m0 + j, x7r, x7i);

                hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d8)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d8), Inverse>(d8, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose8x8_store_f32(d8, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, buf_re[q]);
                transpose8x8_store_f32(d8, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, buf_im[q]);
            }
            for (usize b = 0; b < 8; ++b) {
                run_col_stage1(buf_re, buf_im, b, j1 + b);
            }
        }
    }

    {
        const hn::FixedTag<T, 4> d4;
        auto ld4 = [&](usize idx, hn::Vec<decltype(d4)>& xr, hn::Vec<decltype(d4)>& xi) noexcept {
            if constexpr (SrcIsAoS) {
                hn::LoadInterleaved2(d4, reinterpret_cast<const T*>(src_aos + idx), xr, xi);
            } else {
                xr = hn::LoadU(d4, src_re + idx);
                xi = hn::LoadU(d4, src_im_opt + idx);
            }
        };
        for (; j1 + 4 <= m1; j1 += 4) {
            for (usize q = 0; q < 8; ++q) {
                const usize j = q * m1 + j1;
                hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d4)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld4(j, x0r, x0i);          ld4(m0 + j, x1r, x1i);
                ld4(2 * m0 + j, x2r, x2i); ld4(3 * m0 + j, x3r, x3i);
                ld4(4 * m0 + j, x4r, x4i); ld4(5 * m0 + j, x5r, x5i);
                ld4(6 * m0 + j, x6r, x6i); ld4(7 * m0 + j, x7r, x7i);

                hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d4)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d4), Inverse>(d4, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                if constexpr (IsSame<T, f64>) {
                    transpose4x8_store_f64(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, buf_re[q]);
                    transpose4x8_store_f64(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, buf_im[q]);
                } else {
                    transpose4x8_store_f32(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, buf_re[q]);
                    transpose4x8_store_f32(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, buf_im[q]);
                }
            }
            for (usize b = 0; b < 4; ++b) {
                run_col_stage1(buf_re, buf_im, b, j1 + b);
            }
        }
    }

    // Full-YMM 256-bit fast-path when `m1 == 2` (`N = 128`): `q * 2 + j1` spans 16 contiguous inputs!
    if (m1 == 2 && j1 == 0) {
        if constexpr (IsSame<T, f32>) {
            const hn::FixedTag<f32, 8> d8;
            alignas(64) f32 tmp_r[64];
            alignas(64) f32 tmp_i[64];
            auto ld8 = [&](usize idx, hn::Vec<decltype(d8)>& xr, hn::Vec<decltype(d8)>& xi) noexcept {
                if constexpr (SrcIsAoS) {
                    hn::LoadInterleaved2(d8, reinterpret_cast<const f32*>(src_aos + idx), xr, xi);
                } else {
                    xr = hn::LoadU(d8, src_re + idx);
                    xi = hn::LoadU(d8, src_im_opt + idx);
                }
            };
            for (usize q = 0; q < 8; q += 4) {
                const usize base_j = q * 2;
                hn::Vec<decltype(d8)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d8)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld8(base_j, x0r, x0i);          ld8(m0 + base_j, x1r, x1i);
                ld8(2 * m0 + base_j, x2r, x2i); ld8(3 * m0 + base_j, x3r, x3i);
                ld8(4 * m0 + base_j, x4r, x4i); ld8(5 * m0 + base_j, x5r, x5i);
                ld8(6 * m0 + base_j, x6r, x6i); ld8(7 * m0 + base_j, x7r, x7i);

                hn::Vec<decltype(d8)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d8)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d8), Inverse>(d8, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose8x8_store_f32(d8, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, tmp_r);
                transpose8x8_store_f32(d8, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, tmp_i);
                for (usize s = 0; s < 4; ++s) {
                    hn::StoreU(hn::Load(d8, tmp_r + 16 * s), d8, buf_re[q + s]);
                    hn::StoreU(hn::Load(d8, tmp_r + 16 * s + 8), d8, buf_re[q + s] + 8);
                    hn::StoreU(hn::Load(d8, tmp_i + 16 * s), d8, buf_im[q + s]);
                    hn::StoreU(hn::Load(d8, tmp_i + 16 * s + 8), d8, buf_im[q + s] + 8);
                }
            }
        } else {
            const hn::FixedTag<f64, 4> d4;
            alignas(64) f64 tmp_r[32];
            alignas(64) f64 tmp_i[32];
            auto ld4 = [&](usize idx, hn::Vec<decltype(d4)>& xr, hn::Vec<decltype(d4)>& xi) noexcept {
                if constexpr (SrcIsAoS) {
                    hn::LoadInterleaved2(d4, reinterpret_cast<const f64*>(src_aos + idx), xr, xi);
                } else {
                    xr = hn::LoadU(d4, src_re + idx);
                    xi = hn::LoadU(d4, src_im_opt + idx);
                }
            };
            for (usize q = 0; q < 8; q += 2) {
                const usize base_j = q * 2;
                hn::Vec<decltype(d4)> x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                hn::Vec<decltype(d4)> x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i;
                ld4(base_j, x0r, x0i);          ld4(m0 + base_j, x1r, x1i);
                ld4(2 * m0 + base_j, x2r, x2i); ld4(3 * m0 + base_j, x3r, x3i);
                ld4(4 * m0 + base_j, x4r, x4i); ld4(5 * m0 + base_j, x5r, x5i);
                ld4(6 * m0 + base_j, x6r, x6i); ld4(7 * m0 + base_j, x7r, x7i);

                hn::Vec<decltype(d4)> u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                hn::Vec<decltype(d4)> u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
                bfly8_v<decltype(d4), Inverse>(d4, x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                               x4r, x4i, x5r, x5i, x6r, x6i, x7r, x7i,
                                               u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                                               u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
                transpose4x8_store_f64(d4, u0r, u1r, u2r, u3r, u4r, u5r, u6r, u7r, tmp_r);
                transpose4x8_store_f64(d4, u0i, u1i, u2i, u3i, u4i, u5i, u6i, u7i, tmp_i);
                for (usize s = 0; s < 2; ++s) {
                    hn::StoreU(hn::Load(d4, tmp_r + 16 * s + 0), d4, buf_re[q + s] + 0);
                    hn::StoreU(hn::Load(d4, tmp_r + 16 * s + 4), d4, buf_re[q + s] + 4);
                    hn::StoreU(hn::Load(d4, tmp_r + 16 * s + 8), d4, buf_re[q + s] + 8);
                    hn::StoreU(hn::Load(d4, tmp_r + 16 * s + 12), d4, buf_re[q + s] + 12);
                    hn::StoreU(hn::Load(d4, tmp_i + 16 * s + 0), d4, buf_im[q + s] + 0);
                    hn::StoreU(hn::Load(d4, tmp_i + 16 * s + 4), d4, buf_im[q + s] + 4);
                    hn::StoreU(hn::Load(d4, tmp_i + 16 * s + 8), d4, buf_im[q + s] + 8);
                    hn::StoreU(hn::Load(d4, tmp_i + 16 * s + 12), d4, buf_im[q + s] + 12);
                }
            }
        }
        run_col_stage1(buf_re, buf_im, 0, 0);
        run_col_stage1(buf_re, buf_im, 1, 1);
        return true;
    }

    for (; j1 < m1; ++j1) {
        for (usize q = 0; q < 8; ++q) {
            const usize j = q * m1 + j1;
            T xr[8], xi[8];
            for (usize p = 0; p < 8; ++p) {
                if constexpr (SrcIsAoS) {
                    xr[p] = src_aos[p * m0 + j].re;
                    xi[p] = src_aos[p * m0 + j].im;
                } else {
                    xr[p] = src_re[p * m0 + j];
                    xi[p] = src_im_opt[p * m0 + j];
                }
            }
            portable::bfly8<T, Inverse>(xr[0], xi[0], xr[1], xi[1], xr[2], xi[2], xr[3], xi[3],
                                        xr[4], xi[4], xr[5], xi[5], xr[6], xi[6], xr[7], xi[7],
                                        buf_re[q][0], buf_im[q][0], buf_re[q][1], buf_im[q][1],
                                        buf_re[q][2], buf_im[q][2], buf_re[q][3], buf_im[q][3],
                                        buf_re[q][4], buf_im[q][4], buf_re[q][5], buf_im[q][5],
                                        buf_re[q][6], buf_im[q][6], buf_re[q][7], buf_im[q][7]);
        }
        run_col_stage1(buf_re, buf_im, 0, j1);
    }
    return true;
    }
#else
    (void)src_ptr;
    (void)src_im_opt;
    (void)dst_ptr;
    (void)dst_im_opt;
    (void)stages;
    (void)stage_count;
    (void)scale;
    return false;
#endif
}

// ============================================================================
// Multi-Stage Pipeline Orchestrators (AoS, AoS->SoA, SoA->AoS, SoA->SoA)
// ============================================================================

template <typename T, bool Inverse>
void hwy_exec_aos_dir(const Complex<T>* src, Complex<T>* dst,
                      const StockhamStage* stages, usize stage_count,
                      const T* tw_re, const T* tw_im,
                      T* scratch_base, usize skew_stride, T scale) noexcept {
    if (stage_count == 0) {
        dst[0] = Complex<T>(src[0].re * scale, src[0].im * scale);
        return;
    }
    T* re0 = scratch_base;
    T* im0 = scratch_base + skew_stride;
    if (stage_count == 1) {
        hwy_stage0<T, Inverse, true>(src, nullptr, re0, im0, stages[0].radix, stages[0].m);
        const usize n = as<usize>(stages[0].radix) * stages[0].m;
        const hn::ScalableTag<T> d;
        const usize lanes = hn::Lanes(d);
        const auto v_s = hn::Set(d, scale);
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            auto ur = hn::LoadU(d, re0 + i);
            auto ui = hn::LoadU(d, im0 + i);
            if (scale != T(1)) {
                ur = hn::Mul(ur, v_s);
                ui = hn::Mul(ui, v_s);
            }
            hn::StoreInterleaved2(ur, ui, d, reinterpret_cast<T*>(dst + i));
        }
        for (; i < n; ++i) {
            dst[i] = Complex<T>(re0[i] * scale, im0[i] * scale);
        }
        return;
    }

    T* re1 = scratch_base + 2 * skew_stride;
    T* im1 = scratch_base + 3 * skew_stride;

    if (stage_count == 2 && try_hwy_stage01_radix64<T, Inverse, true, true>(src, nullptr, dst, nullptr, stages, stage_count, scale)) {
        return;
    }
    usize s_start = 1;
    if (stage_count > 2 && try_hwy_stage01_radix64<T, Inverse, true, false>(src, nullptr, re0, im0, stages, stage_count, T(1))) {
        s_start = 2;
    } else {
        hwy_stage0<T, Inverse, true>(src, nullptr, re0, im0, stages[0].radix, stages[0].m);
    }

    for (usize s = s_start; s + 1 < stage_count; ++s) {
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
    if (stages[0].radix == 8 && stages[1].radix == 8 && stages[1].m <= 64) {
        const bool odd_passes = (((stage_count - 1) & 1) != 0);
        T* cur_re = odd_passes ? dst_re : tmp_re;
        T* cur_im = odd_passes ? dst_im : tmp_im;
        T* nxt_re = odd_passes ? tmp_re : dst_re;
        T* nxt_im = odd_passes ? tmp_im : dst_im;
        if (try_hwy_stage01_radix64<T, Inverse, true, false>(src, nullptr, cur_re, cur_im, stages, stage_count, T(1))) {
            for (usize s = 2; s < stage_count; ++s) {
                hwy_stage_general<T, Inverse, false, true>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
                T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
                T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
            }
            return;
        }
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
    if (stage_count == 2 && try_hwy_stage01_radix64<T, Inverse, false, true>(src_re, src_im, dst, nullptr, stages, stage_count, scale)) {
        return;
    }

    T* cur_re = tmp_re;
    T* cur_im = tmp_im;
    T* nxt_re = src_re;
    T* nxt_im = src_im;

    usize s_start = 1;
    if (stage_count > 2 && try_hwy_stage01_radix64<T, Inverse, false, false>(src_re, src_im, cur_re, cur_im, stages, stage_count, T(1))) {
        s_start = 2;
    } else {
        hwy_stage0<T, Inverse, false>(src_re, src_im, cur_re, cur_im, stages[0].radix, stages[0].m);
    }

    for (usize s = s_start; s + 1 < stage_count; ++s) {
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

    usize s_start = 1;
    if (stage_count >= 2 && try_hwy_stage01_radix64<T, Inverse, false, false>(cur_re, cur_im, nxt_re, nxt_im, stages, stage_count, T(1))) {
        s_start = 2;
    } else {
        hwy_stage0<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[0].radix, stages[0].m);
    }
    cur_re = tmp_re; cur_im = tmp_im;
    nxt_re = io_re;  nxt_im = io_im;

    for (usize s = s_start; s < stage_count; ++s) {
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

void SmallCodeletF64(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) {
    if (dir == FftDirection::Forward) {
        hwy_small_codelet_dir<f64, false>(src, dst, n, scale);
    } else {
        hwy_small_codelet_dir<f64, true>(src, dst, n, scale);
    }
}

void SmallCodeletF32(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) {
    if (dir == FftDirection::Forward) {
        hwy_small_codelet_dir<f32, false>(src, dst, n, scale);
    } else {
        hwy_small_codelet_dir<f32, true>(src, dst, n, scale);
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

HWY_EXPORT(SmallCodeletF64);
HWY_EXPORT(SmallCodeletF32);
HWY_EXPORT(StockhamExecAosF64);
HWY_EXPORT(StockhamExecAosF32);
HWY_EXPORT(StockhamExecAosToSoaF64);
HWY_EXPORT(StockhamExecAosToSoaF32);
HWY_EXPORT(StockhamExecSoaToAosF64);
HWY_EXPORT(StockhamExecSoaToAosF32);
HWY_EXPORT(StockhamExecSoaF64);
HWY_EXPORT(StockhamExecSoaF32);

void fft_small_codelet(const c64* src, c64* dst, usize n, FftDirection dir, f64 scale) noexcept {
    if (n <= 8) {
        portable::small_codelet(src, dst, n, dir, scale);
        return;
    }
    HWY_DYNAMIC_DISPATCH(SmallCodeletF64)(src, dst, n, dir, scale);
}

void fft_small_codelet(const c32* src, c32* dst, usize n, FftDirection dir, f32 scale) noexcept {
    if (n <= 8) {
        portable::small_codelet(src, dst, n, dir, scale);
        return;
    }
    HWY_DYNAMIC_DISPATCH(SmallCodeletF32)(src, dst, n, dir, scale);
}

void stockham_exec_aos(const c64* src, c64* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_base, usize skew_stride,
                       FftDirection dir, f64 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosF64)(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
}

void stockham_exec_aos(const c32* src, c32* dst,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_base, usize skew_stride,
                       FftDirection dir, f32 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosF32)(src, dst, stages, stage_count, tw_re, tw_im, scratch_base, skew_stride, dir, scale);
}

void stockham_exec_aos_to_soa(const c64* src, f64* dst_re, f64* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosToSoaF64)(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_aos_to_soa(const c32* src, f32* dst_re, f32* dst_im,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecAosToSoaF32)(src, dst_re, dst_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_soa_to_aos(f64* src_re, f64* src_im, c64* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f64* tw_re, const f64* tw_im,
                              f64* scratch_tmp_re, f64* scratch_tmp_im,
                              FftDirection dir, f64 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaToAosF64)(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir, scale);
}

void stockham_exec_soa_to_aos(f32* src_re, f32* src_im, c32* dst,
                              const StockhamStage* stages, usize stage_count,
                              const f32* tw_re, const f32* tw_im,
                              f32* scratch_tmp_re, f32* scratch_tmp_im,
                              FftDirection dir, f32 scale) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaToAosF32)(src_re, src_im, dst, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir, scale);
}

void stockham_exec_soa(f64* io_re, f64* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f64* tw_re, const f64* tw_im,
                       f64* scratch_tmp_re, f64* scratch_tmp_im,
                       FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaF64)(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

void stockham_exec_soa(f32* io_re, f32* io_im,
                       const StockhamStage* stages, usize stage_count,
                       const f32* tw_re, const f32* tw_im,
                       f32* scratch_tmp_re, f32* scratch_tmp_im,
                       FftDirection dir) noexcept {
    HWY_DYNAMIC_DISPATCH(StockhamExecSoaF32)(io_re, io_im, stages, stage_count, tw_re, tw_im, scratch_tmp_re, scratch_tmp_im, dir);
}

} // namespace keel::fft::detail

#endif // HWY_ONCE
