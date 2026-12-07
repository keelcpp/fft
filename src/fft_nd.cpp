#include "fft_internal.h"

namespace keel::fft {

namespace {

[[nodiscard]] bool compute_product_exact(ArrayRef<usize> dims, usize& out_total) noexcept {
    usize total = 1u;
    for (usize i = 0u; i < dims.size(); ++i) {
        if (dims[i] == 0u) {
            out_total = 0u;
            return true;
        }
        if (total > Limits<usize>::kMax / dims[i]) {
            return false;
        }
        total *= dims[i];
    }
    out_total = total;
    return true;
}

template <typename SrcT, typename DstT, typename CopySliceFn>
[[nodiscard]] Error copy_box_col_major(const SrcT* src, ArrayRef<usize> src_dims,
                                       DstT* dst, ArrayRef<usize> dst_dims,
                                       Allocator* alloc, CopySliceFn&& copy_slice) {
    const usize ndim = src_dims.size();
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<usize> box_dims = Array<usize>::uninit(ndim, scratch.allocator());
    Array<usize> src_strides = Array<usize>::uninit(ndim, scratch.allocator());
    Array<usize> dst_strides = Array<usize>::uninit(ndim, scratch.allocator());
    Array<usize> coord(ndim, usize{0}, scratch.allocator());

    usize s_stride = 1u;
    usize d_stride = 1u;
    usize box_total = 1u;
    for (usize k = 0u; k < ndim; ++k) {
        box_dims[k] = keel::min(src_dims[k], dst_dims[k]);
        box_total = detail::sat_mul(box_total, box_dims[k]);
        src_strides[k] = s_stride;
        dst_strides[k] = d_stride;
        s_stride *= src_dims[k];
        d_stride *= dst_dims[k];
    }
    if (box_total == 0u) {
        return Error::ok();
    }

    const usize inner = box_dims[0];
    if (ndim == 1u) {
        copy_slice(src, dst, inner);
        return Error::ok();
    }

    usize src_off = 0u;
    usize dst_off = 0u;
    while (true) {
        copy_slice(src + src_off, dst + dst_off, inner);
        usize k = 1u;
        while (k < ndim) {
            ++coord[k];
            src_off += src_strides[k];
            dst_off += dst_strides[k];
            if (coord[k] < box_dims[k]) {
                break;
            }
            src_off -= coord[k] * src_strides[k];
            dst_off -= coord[k] * dst_strides[k];
            coord[k] = 0u;
            ++k;
        }
        if (k == ndim) {
            break;
        }
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error run_complex_axes_inplace(MutArrayRef<Complex<T>> buf,
                                             ArrayRef<usize> dims,
                                             usize start_axis,
                                             FftDirection dir,
                                             FftNormalization norm,
                                             Allocator* alloc) {
    const ArrayRef<Complex<T>> buf_ref(buf.data(), buf.size());
    for (usize axis = start_axis; axis < dims.size(); ++axis) {
        if (dims[axis] <= 1u) continue;
        auto layout_res = FftBatchLayout::from_col_major(dims, axis, dims[axis], dims[axis]);
        if (layout_res.is_err()) return layout_res.error();
        KEEL_TRY(fft_batch(buf_ref, layout_res.value(), dir, norm, buf, alloc));
    }
    return Error::ok();
}

template <typename T>
[[nodiscard]] Error fft_nd_complex_impl(ArrayRef<Complex<T>> src, ArrayRef<usize> src_dims,
                                        FftDirection dir, FftNormalization norm,
                                        MutArrayRef<Complex<T>> dst, ArrayRef<usize> dst_dims,
                                        Allocator* alloc) {
    if (src_dims.empty() || src_dims.size() != dst_dims.size()) {
        return ErrorCode::InvalidArgument;
    }
    usize src_total = 0u;
    usize dst_total = 0u;
    if (!compute_product_exact(src_dims, src_total) || !compute_product_exact(dst_dims, dst_total)) {
        return ErrorCode::Overflow;
    }
    if (src.size() != src_total || dst.size() != dst_total) {
        return ErrorCode::InvalidArgument;
    }
    if (dst_total == 0u) {
        return Error::ok();
    }
    const Complex<T> zero(as<T>(0), as<T>(0));
    if (src_total == 0u) {
        keel::fill_n(dst.data(), dst_total, zero);
        return Error::ok();
    }

    bool same_shape = true;
    for (usize k = 0u; k < src_dims.size(); ++k) {
        if (src_dims[k] != dst_dims[k]) {
            same_shape = false;
            break;
        }
    }

    ArenaTemp snap_scratch;
    const Complex<T>* src_ptr = src.data();
    const bool need_snapshot =
        detail::byte_ranges_overlap(src.data(), src_total * sizeof(Complex<T>),
                                    dst.data(), dst_total * sizeof(Complex<T>)) &&
        (!same_shape || src.data() != dst.data());
    if (need_snapshot) {
        snap_scratch = keel::get_scratch(alloc);
        Complex<T>* snap = snap_scratch.arena().try_alloc_array<Complex<T>>(src_total);
        if (!snap) return ErrorCode::Overflow;
        keel::copy_n(src.data(), src_total, snap);
        src_ptr = snap;
    }

    if (same_shape) {
        if (src_ptr != dst.data()) {
            keel::copy_n(src_ptr, dst_total, dst.data());
        }
    } else {
        keel::fill_n(dst.data(), dst_total, zero);
        KEEL_TRY(copy_box_col_major(
            src_ptr, src_dims, dst.data(), dst_dims, alloc,
            [](const Complex<T>* s, Complex<T>* d, usize n) noexcept { keel::copy_n(s, n, d); }));
    }

    return run_complex_axes_inplace(dst, dst_dims, 0u, dir, norm, alloc);
}

template <typename T>
[[nodiscard]] Error fft_nd_real_impl(ArrayRef<T> src, ArrayRef<usize> src_dims,
                                     FftDirection dir, FftNormalization norm,
                                     MutArrayRef<Complex<T>> dst, ArrayRef<usize> dst_dims,
                                     Allocator* alloc) {
    if (src_dims.empty() || src_dims.size() != dst_dims.size()) {
        return ErrorCode::InvalidArgument;
    }
    usize src_total = 0u;
    usize dst_total = 0u;
    if (!compute_product_exact(src_dims, src_total) || !compute_product_exact(dst_dims, dst_total)) {
        return ErrorCode::Overflow;
    }
    if (src.size() != src_total || dst.size() != dst_total) {
        return ErrorCode::InvalidArgument;
    }
    if (dst_total == 0u) {
        return Error::ok();
    }
    const Complex<T> zero(as<T>(0), as<T>(0));
    if (src_total == 0u) {
        keel::fill_n(dst.data(), dst_total, zero);
        return Error::ok();
    }

    bool same_shape = true;
    for (usize k = 0u; k < src_dims.size(); ++k) {
        if (src_dims[k] != dst_dims[k]) {
            same_shape = false;
            break;
        }
    }

    ArenaTemp snap_scratch;
    const T* src_ptr = src.data();
    if (detail::byte_ranges_overlap(src.data(), src_total * sizeof(T),
                                    dst.data(), dst_total * sizeof(Complex<T>))) {
        snap_scratch = keel::get_scratch(alloc);
        T* snap = snap_scratch.arena().try_alloc_array<T>(src_total);
        if (!snap) return ErrorCode::Overflow;
        keel::copy_n(src.data(), src_total, snap);
        src_ptr = snap;
    }

    if (same_shape && dir == FftDirection::Forward && dst_dims[0] > 1u) {
        auto layout0_res = FftBatchLayout::from_col_major(dst_dims, 0u, dst_dims[0], dst_dims[0]);
        if (layout0_res.is_err()) return layout0_res.error();
        KEEL_TRY(fft_batch_real(ArrayRef<T>(src_ptr, src_total), layout0_res.value(), norm, dst, alloc));
        return run_complex_axes_inplace(dst, dst_dims, 1u, dir, norm, alloc);
    }

    auto widen_slice = [](const T* s, Complex<T>* d, usize n) noexcept {
        for (usize i = 0u; i < n; ++i) {
            d[i] = Complex<T>(s[i], as<T>(0));
        }
    };

    if (same_shape) {
        widen_slice(src_ptr, dst.data(), dst_total);
    } else {
        keel::fill_n(dst.data(), dst_total, zero);
        KEEL_TRY(copy_box_col_major(src_ptr, src_dims, dst.data(), dst_dims, alloc, widen_slice));
    }

    return run_complex_axes_inplace(dst, dst_dims, 0u, dir, norm, alloc);
}

} // namespace

Error fft_nd_col_major(ArrayRef<c64> src, ArrayRef<usize> src_dims,
                       FftDirection dir, FftNormalization norm,
                       MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                       Allocator* alloc) {
    return fft_nd_complex_impl<f64>(src, src_dims, dir, norm, dst, dst_dims, alloc);
}

Error fft_nd_col_major(ArrayRef<c32> src, ArrayRef<usize> src_dims,
                       FftDirection dir, FftNormalization norm,
                       MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                       Allocator* alloc) {
    return fft_nd_complex_impl<f32>(src, src_dims, dir, norm, dst, dst_dims, alloc);
}

Error fft_nd_real_col_major(ArrayRef<f64> src, ArrayRef<usize> src_dims,
                            FftDirection dir, FftNormalization norm,
                            MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                            Allocator* alloc) {
    return fft_nd_real_impl<f64>(src, src_dims, dir, norm, dst, dst_dims, alloc);
}

Error fft_nd_real_col_major(ArrayRef<f32> src, ArrayRef<usize> src_dims,
                            FftDirection dir, FftNormalization norm,
                            MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                            Allocator* alloc) {
    return fft_nd_real_impl<f32>(src, src_dims, dir, norm, dst, dst_dims, alloc);
}

} // namespace keel::fft
