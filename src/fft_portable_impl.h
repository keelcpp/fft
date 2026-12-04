#pragma once

#include "fft_internal.h"

namespace keel::fft::portable {

// ============================================================================
// Scalar / Portable Butterfly Helpers (`Radix-2, 3, 4, 5, 8`)
// ============================================================================

template <typename T>
inline void bfly2(T t0r, T t0i, T t1r, T t1i,
                  T& u0r, T& u0i, T& u1r, T& u1i) noexcept {
    u0r = t0r + t1r;
    u0i = t0i + t1i;
    u1r = t0r - t1r;
    u1i = t0i - t1i;
}

template <typename T, bool Inverse>
inline void bfly3(T t0r, T t0i, T t1r, T t1i, T t2r, T t2i,
                  T& u0r, T& u0i, T& u1r, T& u1i, T& u2r, T& u2i) noexcept {
    constexpr T kHalf = T(0.5);
    constexpr T kS3 = as<T>(detail::kSqrt3Over2);
    const T ar = t1r + t2r;
    const T ai = t1i + t2i;
    const T br = t1r - t2r;
    const T bi = t1i - t2i;

    u0r = t0r + ar;
    u0i = t0i + ai;

    const T mr = t0r - kHalf * ar;
    const T mi = t0i - kHalf * ai;
    const T cr = kS3 * bi;
    const T ci = kS3 * br;

    if constexpr (!Inverse) {
        u1r = mr + cr;
        u1i = mi - ci;
        u2r = mr - cr;
        u2i = mi + ci;
    } else {
        u1r = mr - cr;
        u1i = mi + ci;
        u2r = mr + cr;
        u2i = mi - ci;
    }
}

template <typename T, bool Inverse>
inline void bfly4(T t0r, T t0i, T t1r, T t1i, T t2r, T t2i, T t3r, T t3i,
                  T& u0r, T& u0i, T& u1r, T& u1i, T& u2r, T& u2i, T& u3r, T& u3i) noexcept {
    const T s0r = t0r + t2r;
    const T s0i = t0i + t2i;
    const T d0r = t0r - t2r;
    const T d0i = t0i - t2i;

    const T s1r = t1r + t3r;
    const T s1i = t1i + t3i;
    const T d1r = t1r - t3r;
    const T d1i = t1i - t3i;

    u0r = s0r + s1r;
    u0i = s0i + s1i;
    u2r = s0r - s1r;
    u2i = s0i - s1i;

    if constexpr (!Inverse) {
        u1r = d0r + d1i;
        u1i = d0i - d1r;
        u3r = d0r - d1i;
        u3i = d0i + d1r;
    } else {
        u1r = d0r - d1i;
        u1i = d0i + d1r;
        u3r = d0r + d1i;
        u3i = d0i - d1r;
    }
}

template <typename T, bool Inverse>
inline void bfly5(T t0r, T t0i, T t1r, T t1i, T t2r, T t2i, T t3r, T t3i, T t4r, T t4i,
                  T& u0r, T& u0i, T& u1r, T& u1i, T& u2r, T& u2i, T& u3r, T& u3i, T& u4r, T& u4i) noexcept {
    constexpr T c1 = as<T>(detail::kCos2Pi5);
    constexpr T c2 = as<T>(detail::kCos4Pi5);
    constexpr T s1 = as<T>(detail::kSin2Pi5);
    constexpr T s2 = as<T>(detail::kSin4Pi5);

    const T a1r = t1r + t4r;
    const T a1i = t1i + t4i;
    const T a2r = t2r + t3r;
    const T a2i = t2i + t3i;
    const T b1r = t1r - t4r;
    const T b1i = t1i - t4i;
    const T b2r = t2r - t3r;
    const T b2i = t2i - t3i;

    u0r = t0r + a1r + a2r;
    u0i = t0i + a1i + a2i;

    const T m1r = t0r + c1 * a1r + c2 * a2r;
    const T m1i = t0i + c1 * a1i + c2 * a2i;
    const T m2r = t0r + c2 * a1r + c1 * a2r;
    const T m2i = t0i + c2 * a1i + c1 * a2i;

    const T pr = s1 * b1i + s2 * b2i;
    const T pi = s1 * b1r + s2 * b2r;
    const T qr = s2 * b1i - s1 * b2i;
    const T qi = s2 * b1r - s1 * b2r;

    if constexpr (!Inverse) {
        u1r = m1r + pr; u1i = m1i - pi;
        u4r = m1r - pr; u4i = m1i + pi;
        u2r = m2r + qr; u2i = m2i - qi;
        u3r = m2r - qr; u3i = m2i + qi;
    } else {
        u1r = m1r - pr; u1i = m1i + pi;
        u4r = m1r + pr; u4i = m1i - pi;
        u2r = m2r - qr; u2i = m2i + qi;
        u3r = m2r + qr; u3i = m2i - qi;
    }
}

template <typename T, bool Inverse>
inline void bfly7(T t0r, T t0i, T t1r, T t1i, T t2r, T t2i, T t3r, T t3i,
                  T t4r, T t4i, T t5r, T t5i, T t6r, T t6i,
                  T& u0r, T& u0i, T& u1r, T& u1i, T& u2r, T& u2i, T& u3r, T& u3i,
                  T& u4r, T& u4i, T& u5r, T& u5i, T& u6r, T& u6i) noexcept {
    constexpr T c1 = as<T>(detail::kCos2Pi7);
    constexpr T c2 = as<T>(detail::kCos4Pi7);
    constexpr T c3 = as<T>(detail::kCos6Pi7);
    constexpr T s1 = as<T>(detail::kSin2Pi7);
    constexpr T s2 = as<T>(detail::kSin4Pi7);
    constexpr T s3 = as<T>(detail::kSin6Pi7);

    const T a1r = t1r + t6r, a1i = t1i + t6i;
    const T a2r = t2r + t5r, a2i = t2i + t5i;
    const T a3r = t3r + t4r, a3i = t3i + t4i;
    const T b1r = t1r - t6r, b1i = t1i - t6i;
    const T b2r = t2r - t5r, b2i = t2i - t5i;
    const T b3r = t3r - t4r, b3i = t3i - t4i;

    u0r = t0r + a1r + a2r + a3r;
    u0i = t0i + a1i + a2i + a3i;

    const T m1r = t0r + c1 * a1r + c2 * a2r + c3 * a3r;
    const T m1i = t0i + c1 * a1i + c2 * a2i + c3 * a3i;
    const T m2r = t0r + c2 * a1r + c3 * a2r + c1 * a3r;
    const T m2i = t0i + c2 * a1i + c3 * a2i + c1 * a3i;
    const T m3r = t0r + c3 * a1r + c1 * a2r + c2 * a3r;
    const T m3i = t0i + c3 * a1i + c1 * a2i + c2 * a3i;

    const T p1 = s1 * b1i + s2 * b2i + s3 * b3i;
    const T q1 = s1 * b1r + s2 * b2r + s3 * b3r;
    const T p2 = s2 * b1i - s3 * b2i - s1 * b3i;
    const T q2 = s2 * b1r - s3 * b2r - s1 * b3r;
    const T p3 = s3 * b1i - s1 * b2i + s2 * b3i;
    const T q3 = s3 * b1r - s1 * b2r + s2 * b3r;

    if constexpr (!Inverse) {
        u1r = m1r + p1; u1i = m1i - q1;
        u6r = m1r - p1; u6i = m1i + q1;
        u2r = m2r + p2; u2i = m2i - q2;
        u5r = m2r - p2; u5i = m2i + q2;
        u3r = m3r + p3; u3i = m3i - q3;
        u4r = m3r - p3; u4i = m3i + q3;
    } else {
        u1r = m1r - p1; u1i = m1i + q1;
        u6r = m1r + p1; u6i = m1i - q1;
        u2r = m2r - p2; u2i = m2i + q2;
        u5r = m2r + p2; u5i = m2i - q2;
        u3r = m3r - p3; u3i = m3i + q3;
        u4r = m3r + p3; u4i = m3i - q3;
    }
}

template <typename T, bool Inverse>
inline void bfly8(T t0r, T t0i, T t1r, T t1i, T t2r, T t2i, T t3r, T t3i,
                  T t4r, T t4i, T t5r, T t5i, T t6r, T t6i, T t7r, T t7i,
                  T& u0r, T& u0i, T& u1r, T& u1i, T& u2r, T& u2i, T& u3r, T& u3i,
                  T& u4r, T& u4i, T& u5r, T& u5i, T& u6r, T& u6i, T& u7r, T& u7i) noexcept {
    constexpr T c8 = as<T>(detail::kSqrt2Over2);

    T e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i;
    T o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
    bfly4<T, Inverse>(t0r, t0i, t2r, t2i, t4r, t4i, t6r, t6i, e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i);
    bfly4<T, Inverse>(t1r, t1i, t3r, t3i, t5r, t5i, t7r, t7i, o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);

    u0r = e0r + o0r; u0i = e0i + o0i;
    u4r = e0r - o0r; u4i = e0i - o0i;

    T v1r, v1i, v2r, v2i, v3r, v3i;
    if constexpr (!Inverse) {
        v1r = c8 * (o1r + o1i);
        v1i = c8 * (o1i - o1r);
        v2r = o2i;
        v2i = -o2r;
        v3r = c8 * (o3i - o3r);
        v3i = -c8 * (o3r + o3i);
    } else {
        v1r = c8 * (o1r - o1i);
        v1i = c8 * (o1i + o1r);
        v2r = -o2i;
        v2i = o2r;
        v3r = -c8 * (o3r + o3i);
        v3i = c8 * (o3r - o3i);
    }

    u1r = e1r + v1r; u1i = e1i + v1i;
    u5r = e1r - v1r; u5i = e1i - v1i;
    u2r = e2r + v2r; u2i = e2i + v2i;
    u6r = e2r - v2r; u6i = e2i - v2i;
    u3r = e3r + v3r; u3i = e3i + v3i;
    u7r = e3r - v3r; u7i = e3i - v3i;
}

template <typename T, bool Inverse>
inline void tw_mul(T xr, T xi, T wr, T wi, T& tr, T& ti) noexcept {
    if constexpr (!Inverse) {
        tr = xr * wr - xi * wi;
        ti = xr * wi + xi * wr;
    } else {
        tr = xr * wr + xi * wi;
        ti = xi * wr - xr * wi;
    }
}

// ============================================================================
// Direct Small Codelets (`n` in `{1, 2, 3, 4, 5, 8, 16}`)
// ============================================================================

template <typename T, bool Inverse>
void small_codelet_dir(const Complex<T>* src, Complex<T>* dst, usize n, T scale) noexcept {
    if (n == 1) {
        dst[0] = Complex<T>(src[0].re * scale, src[0].im * scale);
        return;
    }
    if (n == 2) {
        T u0r, u0i, u1r, u1i;
        bfly2(src[0].re, src[0].im, src[1].re, src[1].im, u0r, u0i, u1r, u1i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        return;
    }
    if (n == 3) {
        T u0r, u0i, u1r, u1i, u2r, u2i;
        bfly3<T, Inverse>(src[0].re, src[0].im, src[1].re, src[1].im, src[2].re, src[2].im,
                          u0r, u0i, u1r, u1i, u2r, u2i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        dst[2] = Complex<T>(u2r * scale, u2i * scale);
        return;
    }
    if (n == 4) {
        T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
        bfly4<T, Inverse>(src[0].re, src[0].im, src[1].re, src[1].im,
                          src[2].re, src[2].im, src[3].re, src[3].im,
                          u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        dst[2] = Complex<T>(u2r * scale, u2i * scale);
        dst[3] = Complex<T>(u3r * scale, u3i * scale);
        return;
    }
    if (n == 5) {
        T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i;
        bfly5<T, Inverse>(src[0].re, src[0].im, src[1].re, src[1].im, src[2].re, src[2].im,
                          src[3].re, src[3].im, src[4].re, src[4].im,
                          u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        dst[2] = Complex<T>(u2r * scale, u2i * scale);
        dst[3] = Complex<T>(u3r * scale, u3i * scale);
        dst[4] = Complex<T>(u4r * scale, u4i * scale);
        return;
    }
    if (n == 7) {
        T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i;
        bfly7<T, Inverse>(src[0].re, src[0].im, src[1].re, src[1].im, src[2].re, src[2].im,
                          src[3].re, src[3].im, src[4].re, src[4].im, src[5].re, src[5].im,
                          src[6].re, src[6].im,
                          u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        dst[2] = Complex<T>(u2r * scale, u2i * scale);
        dst[3] = Complex<T>(u3r * scale, u3i * scale);
        dst[4] = Complex<T>(u4r * scale, u4i * scale);
        dst[5] = Complex<T>(u5r * scale, u5i * scale);
        dst[6] = Complex<T>(u6r * scale, u6i * scale);
        return;
    }
    if (n == 8) {
        T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i;
        bfly8<T, Inverse>(src[0].re, src[0].im, src[1].re, src[1].im,
                          src[2].re, src[2].im, src[3].re, src[3].im,
                          src[4].re, src[4].im, src[5].re, src[5].im,
                          src[6].re, src[6].im, src[7].re, src[7].im,
                          u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i,
                          u4r, u4i, u5r, u5i, u6r, u6i, u7r, u7i);
        dst[0] = Complex<T>(u0r * scale, u0i * scale);
        dst[1] = Complex<T>(u1r * scale, u1i * scale);
        dst[2] = Complex<T>(u2r * scale, u2i * scale);
        dst[3] = Complex<T>(u3r * scale, u3i * scale);
        dst[4] = Complex<T>(u4r * scale, u4i * scale);
        dst[5] = Complex<T>(u5r * scale, u5i * scale);
        dst[6] = Complex<T>(u6r * scale, u6i * scale);
        dst[7] = Complex<T>(u7r * scale, u7i * scale);
        return;
    }
    if (n == 16) {
        const auto& tw = detail::kCodeletTw<T>;
        T yr[16], yi[16];
        for (usize m = 0; m < 4; ++m) {
            bfly4<T, Inverse>(src[m].re, src[m].im, src[m + 4].re, src[m + 4].im,
                              src[m + 8].re, src[m + 8].im, src[m + 12].re, src[m + 12].im,
                              yr[4 * m + 0], yi[4 * m + 0], yr[4 * m + 1], yi[4 * m + 1],
                              yr[4 * m + 2], yi[4 * m + 2], yr[4 * m + 3], yi[4 * m + 3]);
        }
        for (usize l = 0; l < 4; ++l) {
            const T t0r = yr[l], t0i = yi[l];
            T t1r, t1i, t2r, t2i, t3r, t3i;
            tw_mul<T, Inverse>(yr[4 + l], yi[4 + l], tw.tw16_re[0][l], tw.tw16_im[0][l], t1r, t1i);
            tw_mul<T, Inverse>(yr[8 + l], yi[8 + l], tw.tw16_re[1][l], tw.tw16_im[1][l], t2r, t2i);
            tw_mul<T, Inverse>(yr[12 + l], yi[12 + l], tw.tw16_re[2][l], tw.tw16_im[2][l], t3r, t3i);
            T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
            bfly4<T, Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                              u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
            dst[l]      = Complex<T>(u0r * scale, u0i * scale);
            dst[4 + l]  = Complex<T>(u1r * scale, u1i * scale);
            dst[8 + l]  = Complex<T>(u2r * scale, u2i * scale);
            dst[12 + l] = Complex<T>(u3r * scale, u3i * scale);
        }
        return;
    }
    if (n == 32) {
        const auto& tw = detail::kCodeletTw<T>;
        T yr[32], yi[32];
        for (usize j = 0; j < 4; ++j) {
            bfly8<T, Inverse>(src[j].re, src[j].im, src[4 + j].re, src[4 + j].im,
                              src[8 + j].re, src[8 + j].im, src[12 + j].re, src[12 + j].im,
                              src[16 + j].re, src[16 + j].im, src[20 + j].re, src[20 + j].im,
                              src[24 + j].re, src[24 + j].im, src[28 + j].re, src[28 + j].im,
                              yr[8 * j + 0], yi[8 * j + 0], yr[8 * j + 1], yi[8 * j + 1],
                              yr[8 * j + 2], yi[8 * j + 2], yr[8 * j + 3], yi[8 * j + 3],
                              yr[8 * j + 4], yi[8 * j + 4], yr[8 * j + 5], yi[8 * j + 5],
                              yr[8 * j + 6], yi[8 * j + 6], yr[8 * j + 7], yi[8 * j + 7]);
        }
        for (usize k = 0; k < 8; ++k) {
            const T t0r = yr[k], t0i = yi[k];
            T t1r, t1i, t2r, t2i, t3r, t3i;
            tw_mul<T, Inverse>(yr[8 + k], yi[8 + k], tw.tw32_re[0][k], tw.tw32_im[0][k], t1r, t1i);
            tw_mul<T, Inverse>(yr[16 + k], yi[16 + k], tw.tw32_re[1][k], tw.tw32_im[1][k], t2r, t2i);
            tw_mul<T, Inverse>(yr[24 + k], yi[24 + k], tw.tw32_re[2][k], tw.tw32_im[2][k], t3r, t3i);
            T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
            bfly4<T, Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                              u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
            dst[k]      = Complex<T>(u0r * scale, u0i * scale);
            dst[8 + k]  = Complex<T>(u1r * scale, u1i * scale);
            dst[16 + k] = Complex<T>(u2r * scale, u2i * scale);
            dst[24 + k] = Complex<T>(u3r * scale, u3i * scale);
        }
        return;
    }
    if (n == 64) {
        const auto& tw = detail::kCodeletTw<T>;
        T yr[64], yi[64];
        for (usize j = 0; j < 8; ++j) {
            bfly8<T, Inverse>(src[j].re, src[j].im, src[8 + j].re, src[8 + j].im,
                              src[16 + j].re, src[16 + j].im, src[24 + j].re, src[24 + j].im,
                              src[32 + j].re, src[32 + j].im, src[40 + j].re, src[40 + j].im,
                              src[48 + j].re, src[48 + j].im, src[56 + j].re, src[56 + j].im,
                              yr[8 * j + 0], yi[8 * j + 0], yr[8 * j + 1], yi[8 * j + 1],
                              yr[8 * j + 2], yi[8 * j + 2], yr[8 * j + 3], yi[8 * j + 3],
                              yr[8 * j + 4], yi[8 * j + 4], yr[8 * j + 5], yi[8 * j + 5],
                              yr[8 * j + 6], yi[8 * j + 6], yr[8 * j + 7], yi[8 * j + 7]);
        }
        for (usize k = 0; k < 8; ++k) {
            T tr[8], ti[8], ur[8], ui[8];
            tr[0] = yr[k];
            ti[0] = yi[k];
            for (usize p = 1; p < 8; ++p) {
                tw_mul<T, Inverse>(yr[8 * p + k], yi[8 * p + k],
                                   tw.tw64_re[p - 1][k], tw.tw64_im[p - 1][k], tr[p], ti[p]);
            }
            bfly8<T, Inverse>(tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3],
                              tr[4], ti[4], tr[5], ti[5], tr[6], ti[6], tr[7], ti[7],
                              ur[0], ui[0], ur[1], ui[1], ur[2], ui[2], ur[3], ui[3],
                              ur[4], ui[4], ur[5], ui[5], ur[6], ui[6], ur[7], ui[7]);
            for (usize q = 0; q < 8; ++q) {
                dst[8 * q + k] = Complex<T>(ur[q] * scale, ui[q] * scale);
            }
        }
    }
}

template <typename T>
void small_codelet(const Complex<T>* src, Complex<T>* dst, usize n, FftDirection dir, T scale) noexcept {
    if (dir == FftDirection::Forward) {
        small_codelet_dir<T, false>(src, dst, n, scale);
    } else {
        small_codelet_dir<T, true>(src, dst, n, scale);
    }
}

// ============================================================================
// Portable Stockham Stage Executors (Entry, Middle, Exit, SoA)
// ============================================================================

template <typename T, bool Inverse, bool SrcIsAoS>
void stockham_stage0(const void* src_ptr, const T* src_im_opt,
                     T* dst_re, T* dst_im, u8 radix, usize m) noexcept {
    const auto* src_aos = static_cast<const Complex<T>*>(src_ptr);
    const auto* src_re = static_cast<const T*>(src_ptr);

    auto load_in = [&](usize idx, T& xr, T& xi) noexcept {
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
            for (usize j = 0; j < m; ++j) {
                T x0r, x0i, x1r, x1i;
                load_in(j, x0r, x0i);
                load_in(m + j, x1r, x1i);
                bfly2(x0r, x0i, x1r, x1i, dst_re[2 * j], dst_im[2 * j], dst_re[2 * j + 1], dst_im[2 * j + 1]);
            }
            break;
        case 3:
            for (usize j = 0; j < m; ++j) {
                T x0r, x0i, x1r, x1i, x2r, x2i;
                load_in(j, x0r, x0i);
                load_in(m + j, x1r, x1i);
                load_in(2 * m + j, x2r, x2i);
                bfly3<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i,
                                  dst_re[3 * j], dst_im[3 * j],
                                  dst_re[3 * j + 1], dst_im[3 * j + 1],
                                  dst_re[3 * j + 2], dst_im[3 * j + 2]);
            }
            break;
        case 4:
            for (usize j = 0; j < m; ++j) {
                T x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i;
                load_in(j, x0r, x0i);
                load_in(m + j, x1r, x1i);
                load_in(2 * m + j, x2r, x2i);
                load_in(3 * m + j, x3r, x3i);
                bfly4<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i,
                                  dst_re[4 * j], dst_im[4 * j],
                                  dst_re[4 * j + 1], dst_im[4 * j + 1],
                                  dst_re[4 * j + 2], dst_im[4 * j + 2],
                                  dst_re[4 * j + 3], dst_im[4 * j + 3]);
            }
            break;
        case 5:
            for (usize j = 0; j < m; ++j) {
                T x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i;
                load_in(j, x0r, x0i);
                load_in(m + j, x1r, x1i);
                load_in(2 * m + j, x2r, x2i);
                load_in(3 * m + j, x3r, x3i);
                load_in(4 * m + j, x4r, x4i);
                bfly5<T, Inverse>(x0r, x0i, x1r, x1i, x2r, x2i, x3r, x3i, x4r, x4i,
                                  dst_re[5 * j], dst_im[5 * j],
                                  dst_re[5 * j + 1], dst_im[5 * j + 1],
                                  dst_re[5 * j + 2], dst_im[5 * j + 2],
                                  dst_re[5 * j + 3], dst_im[5 * j + 3],
                                  dst_re[5 * j + 4], dst_im[5 * j + 4]);
            }
            break;
        case 7:
            for (usize j = 0; j < m; ++j) {
                T xr[7], xi[7], ur[7], ui[7];
                for (usize p = 0; p < 7; ++p) load_in(p * m + j, xr[p], xi[p]);
                bfly7<T, Inverse>(xr[0], xi[0], xr[1], xi[1], xr[2], xi[2], xr[3], xi[3],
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
            for (usize j = 0; j < m; ++j) {
                T xr[8], xi[8], ur[8], ui[8];
                for (usize p = 0; p < 8; ++p) load_in(p * m + j, xr[p], xi[p]);
                bfly8<T, Inverse>(xr[0], xi[0], xr[1], xi[1], xr[2], xi[2], xr[3], xi[3],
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

template <typename T, bool Inverse, bool DstIsAoS>
void stockham_stage_general(const T* src_re, const T* src_im,
                            void* dst_ptr, T* dst_im_opt,
                            const detail::StockhamStage& st,
                            const T* tw_re_base, const T* tw_im_base,
                            T scale) noexcept {
    const usize l = st.l;
    const usize m = st.m;
    const usize step_in = m * l;
    const T* wr = tw_re_base + st.tw_off;
    const T* wi = tw_im_base + st.tw_off;

    auto* dst_aos = static_cast<Complex<T>*>(dst_ptr);
    auto* dst_re = static_cast<T*>(dst_ptr);

    auto store_out = [&](usize idx, T ur, T ui) noexcept {
        if constexpr (DstIsAoS) {
            dst_aos[idx] = Complex<T>(ur * scale, ui * scale);
        } else {
            dst_re[idx] = ur;
            dst_im_opt[idx] = ui;
        }
    };

    switch (st.radix) {
        case 2:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (2 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    const T t0r = src_re[in0 + k], t0i = src_im[in0 + k];
                    T t1r, t1i;
                    if (l > 1) {
                        tw_mul<T, Inverse>(src_re[in0 + step_in + k], src_im[in0 + step_in + k], wr[k], wi[k], t1r, t1i);
                    } else {
                        t1r = src_re[in0 + step_in + k];
                        t1i = src_im[in0 + step_in + k];
                    }
                    T u0r, u0i, u1r, u1i;
                    bfly2(t0r, t0i, t1r, t1i, u0r, u0i, u1r, u1i);
                    store_out(out0 + k, u0r, u0i);
                    store_out(out0 + l + k, u1r, u1i);
                }
            }
            break;
        case 3:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (3 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    const T t0r = src_re[in0 + k], t0i = src_im[in0 + k];
                    T t1r, t1i, t2r, t2i;
                    if (l > 1) {
                        tw_mul<T, Inverse>(src_re[in0 + step_in + k], src_im[in0 + step_in + k], wr[k], wi[k], t1r, t1i);
                        tw_mul<T, Inverse>(src_re[in0 + 2 * step_in + k], src_im[in0 + 2 * step_in + k], wr[l + k], wi[l + k], t2r, t2i);
                    } else {
                        t1r = src_re[in0 + step_in + k]; t1i = src_im[in0 + step_in + k];
                        t2r = src_re[in0 + 2 * step_in + k]; t2i = src_im[in0 + 2 * step_in + k];
                    }
                    T u0r, u0i, u1r, u1i, u2r, u2i;
                    bfly3<T, Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, u0r, u0i, u1r, u1i, u2r, u2i);
                    store_out(out0 + k, u0r, u0i);
                    store_out(out0 + l + k, u1r, u1i);
                    store_out(out0 + 2 * l + k, u2r, u2i);
                }
            }
            break;
        case 4:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (4 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    const T t0r = src_re[in0 + k], t0i = src_im[in0 + k];
                    T t1r, t1i, t2r, t2i, t3r, t3i;
                    if (l > 1) {
                        tw_mul<T, Inverse>(src_re[in0 + step_in + k], src_im[in0 + step_in + k], wr[k], wi[k], t1r, t1i);
                        tw_mul<T, Inverse>(src_re[in0 + 2 * step_in + k], src_im[in0 + 2 * step_in + k], wr[l + k], wi[l + k], t2r, t2i);
                        tw_mul<T, Inverse>(src_re[in0 + 3 * step_in + k], src_im[in0 + 3 * step_in + k], wr[2 * l + k], wi[2 * l + k], t3r, t3i);
                    } else {
                        t1r = src_re[in0 + step_in + k]; t1i = src_im[in0 + step_in + k];
                        t2r = src_re[in0 + 2 * step_in + k]; t2i = src_im[in0 + 2 * step_in + k];
                        t3r = src_re[in0 + 3 * step_in + k]; t3i = src_im[in0 + 3 * step_in + k];
                    }
                    T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i;
                    bfly4<T, Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i,
                                      u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i);
                    store_out(out0 + k, u0r, u0i);
                    store_out(out0 + l + k, u1r, u1i);
                    store_out(out0 + 2 * l + k, u2r, u2i);
                    store_out(out0 + 3 * l + k, u3r, u3i);
                }
            }
            break;
        case 5:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (5 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    const T t0r = src_re[in0 + k], t0i = src_im[in0 + k];
                    T t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i;
                    if (l > 1) {
                        tw_mul<T, Inverse>(src_re[in0 + step_in + k], src_im[in0 + step_in + k], wr[k], wi[k], t1r, t1i);
                        tw_mul<T, Inverse>(src_re[in0 + 2 * step_in + k], src_im[in0 + 2 * step_in + k], wr[l + k], wi[l + k], t2r, t2i);
                        tw_mul<T, Inverse>(src_re[in0 + 3 * step_in + k], src_im[in0 + 3 * step_in + k], wr[2 * l + k], wi[2 * l + k], t3r, t3i);
                        tw_mul<T, Inverse>(src_re[in0 + 4 * step_in + k], src_im[in0 + 4 * step_in + k], wr[3 * l + k], wi[3 * l + k], t4r, t4i);
                    } else {
                        t1r = src_re[in0 + step_in + k]; t1i = src_im[in0 + step_in + k];
                        t2r = src_re[in0 + 2 * step_in + k]; t2i = src_im[in0 + 2 * step_in + k];
                        t3r = src_re[in0 + 3 * step_in + k]; t3i = src_im[in0 + 3 * step_in + k];
                        t4r = src_re[in0 + 4 * step_in + k]; t4i = src_im[in0 + 4 * step_in + k];
                    }
                    T u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i;
                    bfly5<T, Inverse>(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i,
                                      u0r, u0i, u1r, u1i, u2r, u2i, u3r, u3i, u4r, u4i);
                    store_out(out0 + k, u0r, u0i);
                    store_out(out0 + l + k, u1r, u1i);
                    store_out(out0 + 2 * l + k, u2r, u2i);
                    store_out(out0 + 3 * l + k, u3r, u3i);
                    store_out(out0 + 4 * l + k, u4r, u4i);
                }
            }
            break;
        case 7:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (7 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    T tr[7], ti[7], ur[7], ui[7];
                    tr[0] = src_re[in0 + k];
                    ti[0] = src_im[in0 + k];
                    if (l > 1) {
                        for (usize p = 1; p < 7; ++p) {
                            tw_mul<T, Inverse>(src_re[in0 + p * step_in + k], src_im[in0 + p * step_in + k],
                                               wr[(p - 1) * l + k], wi[(p - 1) * l + k], tr[p], ti[p]);
                        }
                    } else {
                        for (usize p = 1; p < 7; ++p) {
                            tr[p] = src_re[in0 + p * step_in + k];
                            ti[p] = src_im[in0 + p * step_in + k];
                        }
                    }
                    bfly7<T, Inverse>(tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3],
                                      tr[4], ti[4], tr[5], ti[5], tr[6], ti[6],
                                      ur[0], ui[0], ur[1], ui[1], ur[2], ui[2], ur[3], ui[3],
                                      ur[4], ui[4], ur[5], ui[5], ur[6], ui[6]);
                    for (usize q = 0; q < 7; ++q) {
                        store_out(out0 + q * l + k, ur[q], ui[q]);
                    }
                }
            }
            break;
        case 8:
            for (usize j = 0; j < m; ++j) {
                const usize in0 = j * l;
                const usize out0 = (8 * j) * l;
                for (usize k = 0; k < l; ++k) {
                    T tr[8], ti[8], ur[8], ui[8];
                    tr[0] = src_re[in0 + k];
                    ti[0] = src_im[in0 + k];
                    if (l > 1) {
                        for (usize p = 1; p < 8; ++p) {
                            tw_mul<T, Inverse>(src_re[in0 + p * step_in + k], src_im[in0 + p * step_in + k],
                                               wr[(p - 1) * l + k], wi[(p - 1) * l + k], tr[p], ti[p]);
                        }
                    } else {
                        for (usize p = 1; p < 8; ++p) {
                            tr[p] = src_re[in0 + p * step_in + k];
                            ti[p] = src_im[in0 + p * step_in + k];
                        }
                    }
                    bfly8<T, Inverse>(tr[0], ti[0], tr[1], ti[1], tr[2], ti[2], tr[3], ti[3],
                                      tr[4], ti[4], tr[5], ti[5], tr[6], ti[6], tr[7], ti[7],
                                      ur[0], ui[0], ur[1], ui[1], ur[2], ui[2], ur[3], ui[3],
                                      ur[4], ui[4], ur[5], ui[5], ur[6], ui[6], ur[7], ui[7]);
                    for (usize q = 0; q < 8; ++q) {
                        store_out(out0 + q * l + k, ur[q], ui[q]);
                    }
                }
            }
            break;
        default:
            break;
    }
}

template <typename T, bool Inverse>
void stockham_exec_aos_dir(const Complex<T>* src, Complex<T>* dst,
                           const detail::StockhamStage* stages, usize stage_count,
                           const T* tw_re, const T* tw_im,
                           T* scratch_base, usize skew_stride, T scale) noexcept {
    if (stage_count == 0) {
        dst[0] = Complex<T>(src[0].re * scale, src[0].im * scale);
        return;
    }
    T* re0 = scratch_base;
    T* im0 = scratch_base + skew_stride;
    if (stage_count == 1) {
        stockham_stage0<T, Inverse, true>(src, nullptr, re0, im0, stages[0].radix, stages[0].m);
        const usize n = as<usize>(stages[0].radix) * stages[0].m;
        for (usize i = 0; i < n; ++i) {
            dst[i] = Complex<T>(re0[i] * scale, im0[i] * scale);
        }
        return;
    }
    T* re1 = scratch_base + 2 * skew_stride;
    T* im1 = scratch_base + 3 * skew_stride;

    stockham_stage0<T, Inverse, true>(src, nullptr, re0, im0, stages[0].radix, stages[0].m);
    for (usize s = 1; s + 1 < stage_count; ++s) {
        stockham_stage_general<T, Inverse, false>(re0, im0, re1, im1, stages[s], tw_re, tw_im, T(1));
        T* tr = re0; re0 = re1; re1 = tr;
        T* ti = im0; im0 = im1; im1 = ti;
    }
    stockham_stage_general<T, Inverse, true>(re0, im0, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, scale);
}

template <typename T, bool Inverse>
void stockham_exec_aos_to_soa_dir(const Complex<T>* src, T* dst_re, T* dst_im,
                                  const detail::StockhamStage* stages, usize stage_count,
                                  const T* tw_re, const T* tw_im,
                                  T* tmp_re, T* tmp_im) noexcept {
    if (stage_count == 0) {
        dst_re[0] = src[0].re;
        dst_im[0] = src[0].im;
        return;
    }
    if (stage_count == 1) {
        stockham_stage0<T, Inverse, true>(src, nullptr, dst_re, dst_im, stages[0].radix, stages[0].m);
        return;
    }
    // Choose initial target so after `stage_count - 1` swaps the result lands directly in `(dst_re, dst_im)`!
    const bool odd_total = ((stage_count & 1) != 0);
    T* cur_re = odd_total ? dst_re : tmp_re;
    T* cur_im = odd_total ? dst_im : tmp_im;
    T* nxt_re = odd_total ? tmp_re : dst_re;
    T* nxt_im = odd_total ? tmp_im : dst_im;

    stockham_stage0<T, Inverse, true>(src, nullptr, cur_re, cur_im, stages[0].radix, stages[0].m);
    for (usize s = 1; s < stage_count; ++s) {
        stockham_stage_general<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
}

template <typename T, bool Inverse>
void stockham_exec_soa_to_aos_dir(T* src_re, T* src_im, Complex<T>* dst,
                                  const detail::StockhamStage* stages, usize stage_count,
                                  const T* tw_re, const T* tw_im,
                                  T* tmp_re, T* tmp_im, T scale) noexcept {
    if (stage_count == 0) {
        dst[0] = Complex<T>(src_re[0] * scale, src_im[0] * scale);
        return;
    }
    if (stage_count == 1) {
        stockham_stage_general<T, Inverse, true>(src_re, src_im, dst, nullptr, stages[0], tw_re, tw_im, scale);
        return;
    }
    T* cur_re = tmp_re;
    T* cur_im = tmp_im;
    T* nxt_re = src_re;
    T* nxt_im = src_im;

    stockham_stage0<T, Inverse, false>(src_re, src_im, cur_re, cur_im, stages[0].radix, stages[0].m);
    for (usize s = 1; s + 1 < stage_count; ++s) {
        stockham_stage_general<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
    stockham_stage_general<T, Inverse, true>(cur_re, cur_im, dst, nullptr, stages[stage_count - 1], tw_re, tw_im, scale);
}

template <typename T, bool Inverse>
void stockham_exec_soa_dir(T* io_re, T* io_im,
                           const detail::StockhamStage* stages, usize stage_count,
                           const T* tw_re, const T* tw_im,
                           T* tmp_re, T* tmp_im) noexcept {
    if (stage_count == 0) return;
    T* cur_re = io_re;
    T* cur_im = io_im;
    T* nxt_re = tmp_re;
    T* nxt_im = tmp_im;

    stockham_stage0<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[0].radix, stages[0].m);
    cur_re = tmp_re; cur_im = tmp_im;
    nxt_re = io_re;  nxt_im = io_im;

    for (usize s = 1; s < stage_count; ++s) {
        stockham_stage_general<T, Inverse, false>(cur_re, cur_im, nxt_re, nxt_im, stages[s], tw_re, tw_im, T(1));
        T* tr = cur_re; cur_re = nxt_re; nxt_re = tr;
        T* ti = cur_im; cur_im = nxt_im; nxt_im = ti;
    }
    if (cur_re != io_re) {
        const usize n = stages[stage_count - 1].l * as<usize>(stages[stage_count - 1].radix);
        mem_copy(io_re, cur_re, n * sizeof(T));
        mem_copy(io_im, cur_im, n * sizeof(T));
    }
}

// ============================================================================
// Portable Bluestein & Half-Work RFFT / IRFFT Kernels
// ============================================================================

template <typename T>
void bluestein_pre_chirp(const Complex<T>* src, usize src_len, usize conv_m,
                         const T* chirp_re, const T* chirp_im,
                         FftDirection dir, T* u_re, T* u_im) noexcept {
    if (dir == FftDirection::Forward) {
        for (usize k = 0; k < src_len; ++k) {
            const T xr = src[k].re, xi = src[k].im;
            const T cr = chirp_re[k], ci = chirp_im[k];
            // x * conj(chirp)
            u_re[k] = xr * cr + xi * ci;
            u_im[k] = xi * cr - xr * ci;
        }
    } else {
        for (usize k = 0; k < src_len; ++k) {
            const T xr = src[k].re, xi = src[k].im;
            const T cr = chirp_re[k], ci = chirp_im[k];
            // x * chirp
            u_re[k] = xr * cr - xi * ci;
            u_im[k] = xr * ci + xi * cr;
        }
    }
    if (src_len < conv_m) {
        mem_zero(u_re + src_len, (conv_m - src_len) * sizeof(T));
        mem_zero(u_im + src_len, (conv_m - src_len) * sizeof(T));
    }
}

template <typename T>
void bluestein_pre_chirp_soa(const T* src_re, const T* src_im, usize n, usize conv_m,
                             const T* chirp_re, const T* chirp_im,
                             FftDirection dir, T* u_re, T* u_im) noexcept {
    if (dir == FftDirection::Forward) {
        for (usize k = 0; k < n; ++k) {
            const T xr = src_re[k], xi = src_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            u_re[k] = xr * cr + xi * ci;
            u_im[k] = xi * cr - xr * ci;
        }
    } else {
        for (usize k = 0; k < n; ++k) {
            const T xr = src_re[k], xi = src_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            u_re[k] = xr * cr - xi * ci;
            u_im[k] = xr * ci + xi * cr;
        }
    }
    if (n < conv_m) {
        mem_zero(u_re + n, (conv_m - n) * sizeof(T));
        mem_zero(u_im + n, (conv_m - n) * sizeof(T));
    }
}

template <typename T>
void bluestein_pointwise_mul(T* u_re, T* u_im,
                             const T* vf_re, const T* vf_im,
                             usize conv_m, FftDirection dir) noexcept {
    if (dir == FftDirection::Forward) {
        for (usize i = 0; i < conv_m; ++i) {
            const T ur = u_re[i], ui = u_im[i];
            const T vr = vf_re[i], vi = vf_im[i];
            u_re[i] = ur * vr - ui * vi;
            u_im[i] = ur * vi + ui * vr;
        }
    } else {
        for (usize i = 0; i < conv_m; ++i) {
            const T ur = u_re[i], ui = u_im[i];
            const T vr = vf_re[i], vi = vf_im[i];
            // U * conj(V_fwd)
            u_re[i] = ur * vr + ui * vi;
            u_im[i] = ui * vr - ur * vi;
        }
    }
}

template <typename T>
void bluestein_post_chirp(const T* u_re, const T* u_im, usize n,
                          const T* chirp_re, const T* chirp_im,
                          FftDirection dir, T combined_scale, Complex<T>* dst) noexcept {
    if (dir == FftDirection::Forward) {
        for (usize k = 0; k < n; ++k) {
            const T ur = u_re[k], ui = u_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            dst[k] = Complex<T>((ur * cr + ui * ci) * combined_scale,
                                (ui * cr - ur * ci) * combined_scale);
        }
    } else {
        for (usize k = 0; k < n; ++k) {
            const T ur = u_re[k], ui = u_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            dst[k] = Complex<T>((ur * cr - ui * ci) * combined_scale,
                                (ur * ci + ui * cr) * combined_scale);
        }
    }
}

template <typename T>
void bluestein_post_chirp_soa(const T* u_re, const T* u_im, usize n,
                              const T* chirp_re, const T* chirp_im,
                              FftDirection dir, T combined_scale,
                              T* dst_re, T* dst_im) noexcept {
    if (dir == FftDirection::Forward) {
        for (usize k = 0; k < n; ++k) {
            const T ur = u_re[k], ui = u_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            dst_re[k] = (ur * cr + ui * ci) * combined_scale;
            dst_im[k] = (ui * cr - ur * ci) * combined_scale;
        }
    } else {
        for (usize k = 0; k < n; ++k) {
            const T ur = u_re[k], ui = u_im[k];
            const T cr = chirp_re[k], ci = chirp_im[k];
            dst_re[k] = (ur * cr - ui * ci) * combined_scale;
            dst_im[k] = (ur * ci + ui * cr) * combined_scale;
        }
    }
}

template <typename T, bool WriteConjugateTail>
void rfft_untwist_body(const T* z_re, const T* z_im, usize n,
                       const T* anchor_re, const T* anchor_im,
                       const T* fine_re, const T* fine_im, T scale,
                       Complex<T>* dst) noexcept {
    const usize half = n >> 1;
    const T z0r = z_re[0];
    const T z0i = z_im[0];
    dst[0] = Complex<T>((z0r + z0i) * scale, T(0));
    dst[half] = Complex<T>((z0r - z0i) * scale, T(0));
    if (half <= 1) return;

    const T hs = T(0.5) * scale;
    const usize pairs = (half - 1) >> 1;
    for (usize k = 1; k <= pairs; ++k) {
        const usize m = half - k;
        const T zkr = z_re[k], zki = z_im[k];
        const T zmr = z_re[m], zmi = z_im[m];

        const T er = hs * (zkr + zmr);
        const T ei = hs * (zki - zmi);
        const T o_re = hs * (zki + zmi);
        const T o_im = hs * (zmr - zkr);

        const usize q = k >> detail::kRfftAnchorShift;
        const usize r = k & (detail::kRfftAnchorBlock - 1);
        const T ar = anchor_re[q], ai = anchor_im[q];
        const T fr = fine_re[r], fi = fine_im[r];
        const T wr = ar * fr - ai * fi;
        const T wi = ar * fi + ai * fr;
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
void irfft_twist_body(const Complex<T>* half_src, usize n,
                      const T* anchor_re, const T* anchor_im,
                      const T* fine_re, const T* fine_im,
                      T* z_re, T* z_im) noexcept {
    const usize half = n >> 1;
    const T x0 = half_src[0].re;
    const T xh = half_src[half].re;
    z_re[0] = T(0.5) * (x0 + xh);
    z_im[0] = T(0.5) * (x0 - xh);
    if (half <= 1) return;

    const usize pairs = (half - 1) >> 1;
    for (usize k = 1; k <= pairs; ++k) {
        const usize m = half - k;
        const T xkr = half_src[k].re, xki = half_src[k].im;
        const T xmr = half_src[m].re, xmi = half_src[m].im;

        const T er = T(0.5) * (xkr + xmr);
        const T ei = T(0.5) * (xki - xmi);
        const T ur = T(0.5) * (xkr - xmr);
        const T ui = T(0.5) * (xki + xmi);

        const usize q = k >> detail::kRfftAnchorShift;
        const usize r = k & (detail::kRfftAnchorBlock - 1);
        const T ar = anchor_re[q], ai = anchor_im[q];
        const T fr = fine_re[r], fi = fine_im[r];
        const T wr = ar * fr - ai * fi;
        const T wi = ar * fi + ai * fr;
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
void rfft_untwist_aos_range_body(const Complex<T>* z, usize n,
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

    const T hs = T(0.5) * scale;
    const usize k_lo = (pair_beg < 1) ? usize{1} : pair_beg;
    const usize k_hi = (pair_end > pairs + 1) ? (pairs + 1) : pair_end;

    for (usize k = k_lo; k < k_hi; ++k) {
        const usize m = half - k;
        const T zkr = z[k].re, zki = z[k].im;
        const T zmr = z[m].re, zmi = z[m].im;

        const T er = hs * (zkr + zmr);
        const T ei = hs * (zki - zmi);
        const T o_re = hs * (zki + zmi);
        const T o_im = hs * (zmr - zkr);

        const usize q = k >> detail::kRfftAnchorShift;
        const usize r = k & (detail::kRfftAnchorBlock - 1);
        const T ar = anchor_re[q], ai = anchor_im[q];
        const T fr = fine_re[r], fi = fine_im[r];
        const T wr = ar * fr - ai * fi;
        const T wi = ar * fi + ai * fr;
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
void irfft_twist_aos_range_body(const Complex<T>* half_src, usize n,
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

    const usize k_lo = (pair_beg < 1) ? usize{1} : pair_beg;
    const usize k_hi = (pair_end > pairs + 1) ? (pairs + 1) : pair_end;

    for (usize k = k_lo; k < k_hi; ++k) {
        const usize m = half - k;
        const T xkr = half_src[k].re, xki = half_src[k].im;
        const T xmr = half_src[m].re, xmi = half_src[m].im;

        const T er = T(0.5) * (xkr + xmr);
        const T ei = T(0.5) * (xki - xmi);
        const T ur = T(0.5) * (xkr - xmr);
        const T ui = T(0.5) * (xki + xmi);

        const usize q = k >> detail::kRfftAnchorShift;
        const usize r = k & (detail::kRfftAnchorBlock - 1);
        const T ar = anchor_re[q], ai = anchor_im[q];
        const T fr = fine_re[r], fi = fine_im[r];
        const T wr = ar * fr - ai * fi;
        const T wi = ar * fi + ai * fr;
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

template <typename Elem>
void transpose_complex_portable(const Elem* src, usize src_ld,
                                Elem* dst, usize dst_ld,
                                usize rows, usize cols) noexcept {
    constexpr usize kBlk = 8;
    Elem tile[kBlk][kBlk];

    const usize r_body = rows & ~(kBlk - 1);
    const usize c_body = cols & ~(kBlk - 1);

    for (usize r0 = 0; r0 < r_body; r0 += kBlk) {
        for (usize c0 = 0; c0 < c_body; c0 += kBlk) {
            for (usize r = 0; r < kBlk; ++r) {
                const Elem* s_row = src + (r0 + r) * src_ld + c0;
                for (usize c = 0; c < kBlk; ++c) {
                    tile[c][r] = s_row[c];
                }
            }
            for (usize c = 0; c < kBlk; ++c) {
                Elem* d_row = dst + (c0 + c) * dst_ld + r0;
                for (usize r = 0; r < kBlk; ++r) {
                    d_row[r] = tile[c][r];
                }
            }
        }
        if (c_body < cols) {
            for (usize r = r0; r < r0 + kBlk; ++r) {
                const Elem* s_row = src + r * src_ld;
                for (usize c = c_body; c < cols; ++c) {
                    dst[c * dst_ld + r] = s_row[c];
                }
            }
        }
    }
    if (r_body < rows) {
        for (usize r = r_body; r < rows; ++r) {
            const Elem* s_row = src + r * src_ld;
            for (usize c = 0; c < cols; ++c) {
                dst[c * dst_ld + r] = s_row[c];
            }
        }
    }
}

template <typename Elem>
void transpose_square_inplace_portable(Elem* data, usize n) noexcept {
    if (n <= 1) return;
    constexpr usize kBlk = 8;
    Elem tile_a[kBlk][kBlk];
    Elem tile_b[kBlk][kBlk];
    const usize body = n & ~(kBlk - 1);

    for (usize r0 = 0; r0 < body; r0 += kBlk) {
        // Diagonal tile
        for (usize r = 0; r < kBlk; ++r) {
            for (usize c = r + 1; c < kBlk; ++c) {
                const usize idx1 = (r0 + r) * n + (r0 + c);
                const usize idx2 = (r0 + c) * n + (r0 + r);
                const Elem tmp = data[idx1];
                data[idx1] = data[idx2];
                data[idx2] = tmp;
            }
        }
        // Off-diagonal tile pairs
        for (usize c0 = r0 + kBlk; c0 < body; c0 += kBlk) {
            for (usize r = 0; r < kBlk; ++r) {
                const Elem* ra = data + (r0 + r) * n + c0;
                const Elem* rb = data + (c0 + r) * n + r0;
                for (usize c = 0; c < kBlk; ++c) {
                    tile_a[c][r] = ra[c];
                    tile_b[c][r] = rb[c];
                }
            }
            for (usize r = 0; r < kBlk; ++r) {
                Elem* ra = data + (r0 + r) * n + c0;
                Elem* rb = data + (c0 + r) * n + r0;
                for (usize c = 0; c < kBlk; ++c) {
                    ra[c] = tile_b[r][c];
                    rb[c] = tile_a[r][c];
                }
            }
        }
    }
    for (usize r = body; r < n; ++r) {
        for (usize c = 0; c < r; ++c) {
            const usize idx1 = r * n + c;
            const usize idx2 = c * n + r;
            const Elem tmp = data[idx1];
            data[idx1] = data[idx2];
            data[idx2] = tmp;
        }
    }
}

template <typename T, bool Inverse>
void six_step_twiddle_mul_store_dir(const Complex<T>* src, Complex<T>* dst, usize n1,
                                    const T* anchor_re, const T* anchor_im,
                                    const T* fine_re, const T* fine_im) noexcept {
    constexpr usize kBlk = detail::kSixStepAnchorBlock;
    const T sr = fine_re[1];
    const T si = fine_im[1];
    usize q = 0;
    for (usize k0 = 0; k0 < n1; k0 += kBlk, ++q) {
        const usize lim = (k0 + kBlk <= n1) ? (k0 + kBlk) : n1;
        T wr = anchor_re[q];
        T wi = anchor_im[q];
        for (usize k = k0; k < lim; ++k) {
            const T xr = src[k].re;
            const T xi = src[k].im;
            if constexpr (!Inverse) {
                dst[k] = Complex<T>(xr * wr - xi * wi, xr * wi + xi * wr);
            } else {
                dst[k] = Complex<T>(xr * wr + xi * wi, xi * wr - xr * wi);
            }
            const T nwr = wr * sr - wi * si;
            const T nwi = wr * si + wi * sr;
            wr = nwr;
            wi = nwi;
        }
    }
}

} // namespace keel::fft::portable
