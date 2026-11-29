#include "fft_portable_impl.h"

namespace keel::fft::detail {

void rfft_twist_full_unit_stride(const f64* z_re, const f64* z_im, usize n, const c64* w_full, f64 scale,
                                 c64* dst) noexcept {
    portable_rfft_twist_full(z_re, z_im, n, w_full, scale, dst, 1);
}

void rfft_twist_full_unit_stride(const f32* z_re, const f32* z_im, usize n, const c32* w_full, f32 scale,
                                 c32* dst) noexcept {
    portable_rfft_twist_full(z_re, z_im, n, w_full, scale, dst, 1);
}

void rfft_twist_half_unit_stride(const f64* z_re, const f64* z_im, usize n, const c64* w_full, f64 scale,
                                 c64* half_dst) noexcept {
    portable_rfft_twist_half(z_re, z_im, n, w_full, scale, half_dst, 1);
}

void rfft_twist_half_unit_stride(const f32* z_re, const f32* z_im, usize n, const c32* w_full, f32 scale,
                                 c32* half_dst) noexcept {
    portable_rfft_twist_half(z_re, z_im, n, w_full, scale, half_dst, 1);
}

void irfft_untwist_conj_unit_stride(const c64* half_src, usize n, const c64* w_full, f64* z_re,
                                    f64* z_im) noexcept {
    portable_irfft_untwist_conj(half_src, 1, n, w_full, z_re, z_im);
}

void irfft_untwist_conj_unit_stride(const c32* half_src, usize n, const c32* w_full, f32* z_re,
                                    f32* z_im) noexcept {
    portable_irfft_untwist_conj(half_src, 1, n, w_full, z_re, z_im);
}

void irfft_store_interleaved_unit_stride(const f64* z_re, const f64* z_im, usize half, f64 post_scale,
                                         f64* real_dst) noexcept {
    portable_irfft_store_interleaved(z_re, z_im, half, post_scale, real_dst, 1);
}

void irfft_store_interleaved_unit_stride(const f32* z_re, const f32* z_im, usize half, f32 post_scale,
                                         f32* real_dst) noexcept {
    portable_irfft_store_interleaved(z_re, z_im, half, post_scale, real_dst, 1);
}

namespace {

template <typename T>
void portable_stockham_soa_exec(T* re, T* im, usize n, const T* stage_tw, T* tmp_re, T* tmp_im) noexcept {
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

    const usize quarter = n >> 2;
    for (usize p = 0; p < quarter; ++p) {
        const T x0_re = re[p], x0_im = im[p];
        const T x1_re = re[p + quarter], x1_im = im[p + quarter];
        const T x2_re = re[p + 2 * quarter], x2_im = im[p + 2 * quarter];
        const T x3_re = re[p + 3 * quarter], x3_im = im[p + 3 * quarter];

        const T t0_re = x0_re + x2_re, t0_im = x0_im + x2_im;
        const T t1_re = x0_re - x2_re, t1_im = x0_im - x2_im;
        const T t2_re = x1_re + x3_re, t2_im = x1_im + x3_im;
        const T t3_re = x1_re - x3_re, t3_im = x1_im - x3_im;

        const usize ob = 4 * p;
        tmp_re[ob + 0] = t0_re + t2_re;
        tmp_im[ob + 0] = t0_im + t2_im;
        tmp_re[ob + 1] = t1_re + t3_im;
        tmp_im[ob + 1] = t1_im - t3_re;
        tmp_re[ob + 2] = t0_re - t2_re;
        tmp_im[ob + 2] = t0_im - t2_im;
        tmp_re[ob + 3] = t1_re - t3_im;
        tmp_im[ob + 3] = t1_im + t3_re;
    }

    T* cur_re = tmp_re;
    T* cur_im = tmp_im;
    T* nxt_re = re;
    T* nxt_im = im;
    const T* tw = stage_tw;
    usize m = 4;

    while (4 * m <= n) {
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
            for (usize k = 0; k < m; ++k) {
                const T u_re = cur_re[ib + k];
                const T u_im = cur_im[ib + k];
                const T v_re = cur_re[ib + quarter + k];
                const T v_im = cur_im[ib + quarter + k];
                const T w_re = cur_re[ib + 2 * quarter + k];
                const T w_im = cur_im[ib + 2 * quarter + k];
                const T z_re = cur_re[ib + 3 * quarter + k];
                const T z_im = cur_im[ib + 3 * quarter + k];

                const T x1re = v_re * sw1r[k] - v_im * sw1i[k];
                const T x1im = v_re * sw1i[k] + v_im * sw1r[k];
                const T x2re = w_re * sw2r[k] - w_im * sw2i[k];
                const T x2im = w_re * sw2i[k] + w_im * sw2r[k];
                const T x3re = z_re * sw3r[k] - z_im * sw3i[k];
                const T x3im = z_re * sw3i[k] + z_im * sw3r[k];

                const T are = u_re + x2re, aim = u_im + x2im;
                const T bre = u_re - x2re, bim = u_im - x2im;
                const T cre = x1re + x3re, cim = x1im + x3im;
                const T dre = x1re - x3re, dim = x1im - x3im;

                nxt_re[ob + k] = are + cre;
                nxt_im[ob + k] = aim + cim;
                nxt_re[ob + m + k] = bre + dim;
                nxt_im[ob + m + k] = bim - dre;
                nxt_re[ob + 2 * m + k] = are - cre;
                nxt_im[ob + 2 * m + k] = aim - cim;
                nxt_re[ob + 3 * m + k] = bre - dim;
                nxt_im[ob + 3 * m + k] = bim + dre;
            }
        }
        tw += 6 * m;
        m <<= 2;
        keel::swap(cur_re, nxt_re);
        keel::swap(cur_im, nxt_im);
    }

    if (2 * m == n) {
        const T* wr = tw;
        const T* wi = tw + m;
        for (usize k = 0; k < m; ++k) {
            const T u_re = cur_re[k];
            const T u_im = cur_im[k];
            const T v_re = cur_re[m + k];
            const T v_im = cur_im[m + k];
            const T bv_re = v_re * wr[k] - v_im * wi[k];
            const T bv_im = v_re * wi[k] + v_im * wr[k];
            nxt_re[k] = u_re + bv_re;
            nxt_im[k] = u_im + bv_im;
            nxt_re[m + k] = u_re - bv_re;
            nxt_im[m + k] = u_im - bv_im;
        }
        keel::swap(cur_re, nxt_re);
        keel::swap(cur_im, nxt_im);
    }

    if (cur_re != re) {
        mem_copy(re, cur_re, n * sizeof(T));
        mem_copy(im, cur_im, n * sizeof(T));
    }
}

template <typename T, typename Cplx>
void portable_c2c_pow2_planned(Cplx* buf, usize n, const T* stage_tw, bool inverse, T scale) noexcept {
    if (n <= 1) return;
    ScratchScope scratch;
    T* re = scratch.alloc<T>(n);
    T* im = scratch.alloc<T>(n);
    T* tmp_re = scratch.alloc<T>(n);
    T* tmp_im = scratch.alloc<T>(n);
    if (inverse) {
        for (usize k = 0; k < n; ++k) {
            re[k] = buf[k].re;
            im[k] = -buf[k].im;
        }
    } else {
        for (usize k = 0; k < n; ++k) {
            re[k] = buf[k].re;
            im[k] = buf[k].im;
        }
    }
    portable_stockham_soa_exec<T>(re, im, n, stage_tw, tmp_re, tmp_im);
    const T im_scale = inverse ? -scale : scale;
    for (usize k = 0; k < n; ++k) {
        buf[k] = Cplx(re[k] * scale, im[k] * im_scale);
    }
}

template <typename T, typename Cplx>
void portable_rfft_pow2_batch_unit_stride(const T* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                          Cplx* dst_ptr, usize outer_dst_step, usize n, const T* half_stage_tw,
                                          const T* twist_tw, bool full_spectrum, T scale) noexcept {
    if (outer_count == 0) return;
    const usize half = n >> 1;
    const usize quarter = half >> 1;
    const T* twist_re = twist_tw;
    const T* twist_im = twist_tw + half;
    const T half_scale = T(0.5) * scale;

    ScratchScope scratch;
    T* re = scratch.alloc<T>(half);
    T* im = scratch.alloc<T>(half);
    T* tmp_re = scratch.alloc<T>(half);
    T* tmp_im = scratch.alloc<T>(half);

    const usize full_pairs = use_len >> 1;
    for (usize o = 0; o < outer_count; ++o) {
        const T* src = src_ptr + o * outer_src_step;
        Cplx* dst = dst_ptr + o * outer_dst_step;

        for (usize m = 0; m < full_pairs; ++m) {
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

        portable_stockham_soa_exec<T>(re, im, half, half_stage_tw, tmp_re, tmp_im);

        dst[0] = Cplx((re[0] + im[0]) * scale, T(0));
        dst[half] = Cplx((re[0] - im[0]) * scale, T(0));
        if (quarter > 0) {
            const T zq_re = re[quarter] * scale;
            const T zq_im = im[quarter] * scale;
            dst[quarter] = Cplx(zq_re, -zq_im);
            if (full_spectrum) {
                dst[half + quarter] = Cplx(zq_re, zq_im);
            }
        }
        for (usize k = 1; k < quarter; ++k) {
            const T zk_re = re[k], zk_im = im[k];
            const T zj_re = re[half - k], zj_im = -im[half - k];
            const T e_re = half_scale * (zk_re + zj_re);
            const T e_im = half_scale * (zk_im + zj_im);
            const T d_re = half_scale * (zk_re - zj_re);
            const T d_im = half_scale * (zk_im - zj_im);
            const T o_re = d_im, o_im = -d_re;
            const T wk_re = twist_re[k], wk_im = twist_im[k];
            const T wo_re = wk_re * o_re - wk_im * o_im;
            const T wo_im = wk_re * o_im + wk_im * o_re;

            dst[k] = Cplx(e_re + wo_re, e_im + wo_im);
            dst[half - k] = Cplx(e_re - wo_re, -(e_im - wo_im));
            if (full_spectrum) {
                dst[half + k] = Cplx(e_re - wo_re, e_im - wo_im);
                dst[n - k] = Cplx(e_re + wo_re, -(e_im + wo_im));
            }
        }
    }
}

} // namespace

void stockham_soa_stages_planned(f64* re, f64* im, usize n, const f64* stage_tw, f64* tmp_re, f64* tmp_im) noexcept {
    portable_stockham_soa_exec<f64>(re, im, n, stage_tw, tmp_re, tmp_im);
}

void stockham_soa_stages_planned(f32* re, f32* im, usize n, const f32* stage_tw, f32* tmp_re, f32* tmp_im) noexcept {
    portable_stockham_soa_exec<f32>(re, im, n, stage_tw, tmp_re, tmp_im);
}

void c2c_pow2_planned(c64* buf, usize n, const f64* stage_tw, bool inverse, f64 scale) noexcept {
    portable_c2c_pow2_planned<f64, c64>(buf, n, stage_tw, inverse, scale);
}

void c2c_pow2_planned(c32* buf, usize n, const f32* stage_tw, bool inverse, f32 scale) noexcept {
    portable_c2c_pow2_planned<f32, c32>(buf, n, stage_tw, inverse, scale);
}

void rfft_pow2_batch_unit_stride(const f64* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                 c64* dst_ptr, usize outer_dst_step, usize n, const f64* half_stage_tw,
                                 const f64* twist_tw, bool full_spectrum, f64 scale) noexcept {
    portable_rfft_pow2_batch_unit_stride<f64, c64>(src_ptr, use_len, outer_count, outer_src_step, dst_ptr,
                                                   outer_dst_step, n, half_stage_tw, twist_tw, full_spectrum, scale);
}

void rfft_pow2_batch_unit_stride(const f32* src_ptr, usize use_len, usize outer_count, usize outer_src_step,
                                 c32* dst_ptr, usize outer_dst_step, usize n, const f32* half_stage_tw,
                                 const f32* twist_tw, bool full_spectrum, f32 scale) noexcept {
    portable_rfft_pow2_batch_unit_stride<f32, c32>(src_ptr, use_len, outer_count, outer_src_step, dst_ptr,
                                                   outer_dst_step, n, half_stage_tw, twist_tw, full_spectrum, scale);
}

} // namespace keel::fft::detail

namespace keel::fft::fft_kernels {

namespace {

template <typename T, typename Cplx>
void soa_wrap(Cplx* buf, usize n, const Cplx* w_fwd,
              void (*stages_fn)(T*, T*, usize, const Cplx*) noexcept) noexcept {
    if (n <= 1) return;
    detail::ScratchScope scratch;
    T* re = scratch.alloc<T>(n);
    T* im = scratch.alloc<T>(n);
    for (usize i = 0; i < n; ++i) {
        re[i] = buf[i].re;
        im[i] = buf[i].im;
    }
    stages_fn(re, im, n, w_fwd);
    for (usize i = 0; i < n; ++i) {
        buf[i] = Cplx(re[i], im[i]);
    }
}

} // namespace

void fft_radix2_inplace(c64* buf, usize n, const c64* w_fwd) noexcept {
    if (detail::is_pow4(n) && n >= 64) {
        detail::portable_radix4_pow4_inplace(buf, n, w_fwd);
    } else {
        detail::portable_radix2_inplace(buf, n, w_fwd);
    }
}

void fft_radix2_inplace(c32* buf, usize n, const c32* w_fwd) noexcept {
    if (detail::is_pow4(n) && n >= 64) {
        detail::portable_radix4_pow4_inplace(buf, n, w_fwd);
    } else {
        detail::portable_radix2_inplace(buf, n, w_fwd);
    }
}

void fft_radix4_inplace(c64* buf, usize n, const c64* w_fwd) noexcept {
    detail::portable_radix4_pow4_inplace(buf, n, w_fwd);
}

void fft_radix4_inplace(c32* buf, usize n, const c32* w_fwd) noexcept {
    detail::portable_radix4_pow4_inplace(buf, n, w_fwd);
}

void fft_stockham_inplace(c64* buf, usize n, const c64* w_fwd) noexcept {
    detail::portable_stockham_inplace(buf, n, w_fwd);
}

void fft_stockham_inplace(c32* buf, usize n, const c32* w_fwd) noexcept {
    detail::portable_stockham_inplace(buf, n, w_fwd);
}

void fft_radix2_soa_inplace(c64* buf, usize n, const c64* w_fwd) noexcept {
    soa_wrap<f64, c64>(buf, n, w_fwd, &detail::portable_radix2_soa_stages_inplace<f64, c64>);
}

void fft_radix2_soa_inplace(c32* buf, usize n, const c32* w_fwd) noexcept {
    soa_wrap<f32, c32>(buf, n, w_fwd, &detail::portable_radix2_soa_stages_inplace<f32, c32>);
}

void fft_radix4_soa_inplace(c64* buf, usize n, const c64* w_fwd) noexcept {
    soa_wrap<f64, c64>(buf, n, w_fwd, &detail::portable_radix4_pow4_soa_stages_inplace<f64, c64>);
}

void fft_radix4_soa_inplace(c32* buf, usize n, const c32* w_fwd) noexcept {
    soa_wrap<f32, c32>(buf, n, w_fwd, &detail::portable_radix4_pow4_soa_stages_inplace<f32, c32>);
}

void fft_soa_stages_inplace(f64* re, f64* im, usize n, const c64* w_fwd) noexcept {
    if (detail::is_pow4(n) && n >= 64) {
        detail::portable_radix4_pow4_soa_stages_inplace(re, im, n, w_fwd);
    } else {
        detail::portable_radix2_soa_stages_inplace(re, im, n, w_fwd);
    }
}

void fft_soa_stages_inplace(f32* re, f32* im, usize n, const c32* w_fwd) noexcept {
    if (detail::is_pow4(n) && n >= 64) {
        detail::portable_radix4_pow4_soa_stages_inplace(re, im, n, w_fwd);
    } else {
        detail::portable_radix2_soa_stages_inplace(re, im, n, w_fwd);
    }
}

} // namespace keel::fft::fft_kernels
