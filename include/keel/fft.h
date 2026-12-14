#pragma once

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/result.h"

namespace keel::fft {

enum class FftDirection : i8 {
    Forward = -1,
    Inverse = 1,
};

enum class FftNormalization : u8 {
    None = 0,
    Backward,
    Ortho,
};

enum class FftStorageOrder : u8 {
    ColMajor = 0,
    RowMajor = 1,
};

enum class FftAlgorithm : u8 {
    Trivial = 0,
    Stockham = 1,
    Bluestein = 2,
};

enum class DctKind : u8 {
    Type1 = 1,
    Type2 = 2,
    Type3 = 3,
    Type4 = 4,
};

namespace detail {

template <typename T>
struct Identity {
    using Type = T;
};

template <typename T>
using NonDeduced = typename Identity<T>::Type;

[[nodiscard]] constexpr usize sat_mul(usize a, usize b) noexcept {
    if (a == 0 || b == 0) return 0;
    if (a > Limits<usize>::kMax / b) return Limits<usize>::kMax;
    return a * b;
}

template <typename T>
[[nodiscard]] constexpr bool ranges_disjoint(const T* a, const T* b, usize count) noexcept {
    if (count == 0) return true;
    if (__builtin_is_constant_evaluated()) return a != b;
    const usize pa = reinterpret_cast<usize>(a);
    const usize pb = reinterpret_cast<usize>(b);
    const usize bytes = count * sizeof(T);
    return (pa < pb) ? (pb - pa >= bytes) : (pa - pb >= bytes);
}

} // namespace detail

// Half-spectrum complex bin count for an N-point real-to-complex transform (`rfft`).
[[nodiscard]] constexpr usize rfft_spectrum_len(usize n) noexcept {
    return n / 2 + 1;
}

// Total complex element count for a 2-D `rfft_2d` / `irfft_2d` buffer:
// - `ColMajor`: `(rows / 2 + 1) * cols` (contiguous `rows` axis is compressed)
// - `RowMajor`: `rows * (cols / 2 + 1)` (contiguous `cols` axis is compressed)
[[nodiscard]] constexpr usize rfft_2d_complex_count(
    usize rows, usize cols, FftStorageOrder order = FftStorageOrder::ColMajor) noexcept {
    if (rows == 0 || cols == 0) return 0;
    return (order == FftStorageOrder::ColMajor)
               ? detail::sat_mul(rows / 2 + 1, cols)
               : detail::sat_mul(rows, cols / 2 + 1);
}

// Total complex element count for a 3-D `rfft_3d` / `irfft_3d` buffer:
// - `ColMajor`: `(d0 / 2 + 1) * d1 * d2` (contiguous `d0` axis is compressed)
// - `RowMajor`: `d0 * d1 * (d2 / 2 + 1)` (contiguous `d2` axis is compressed)
[[nodiscard]] constexpr usize rfft_3d_complex_count(
    usize d0, usize d1, usize d2, FftStorageOrder order = FftStorageOrder::ColMajor) noexcept {
    if (d0 == 0 || d1 == 0 || d2 == 0) return 0;
    return (order == FftStorageOrder::ColMajor)
               ? detail::sat_mul(d0 / 2 + 1, detail::sat_mul(d1, d2))
               : detail::sat_mul(detail::sat_mul(d0, d1), d2 / 2 + 1);
}

// General strided batch layout for transforming N-D tensors along an arbitrary axis in a single call.
// For each outer index `o` in `[0, outer_count)` and inner index `i` in `[0, inner_count)`:
//   src_base = o * outer_src_step + i * inner_step
//   dst_base = o * outer_dst_step + i * inner_step
//   src_elem(k) = src[src_base + k * elem_stride]             for k in [0, input_len)
//   dst_elem(k) = dst[dst_base + k * effective_dst_stride()]  for k in [0, out_len)
struct FftBatchLayout {
    usize input_len = 0;
    usize fft_len = 0;
    usize elem_stride = 1;
    usize dst_elem_stride = 0;
    usize inner_count = 1;
    usize inner_step = 1;
    usize outer_count = 1;
    usize outer_src_step = 0;
    usize outer_dst_step = 0;

    [[nodiscard]] constexpr usize effective_fft_len() const noexcept {
        return (fft_len > 0) ? fft_len : input_len;
    }

    [[nodiscard]] constexpr usize effective_dst_stride() const noexcept {
        return (dst_elem_stride > 0) ? dst_elem_stride : elem_stride;
    }

    // Contiguous batch of `batch_count` 1-D signals, each of length `in_len`.
    [[nodiscard]] static constexpr FftBatchLayout contiguous(
        usize batch_count, usize in_len, usize target_fft_len = 0, usize dst_slice_len = 0) noexcept {
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_step = (dst_slice_len > 0) ? dst_slice_len : n;
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = 1,
            .dst_elem_stride = 1,
            .inner_count = 1,
            .inner_step = 1,
            .outer_count = batch_count,
            .outer_src_step = in_len,
            .outer_dst_step = out_step,
        };
    }

    // Column-major N-D tensor with shape `dims` transforming along `axis` (0-indexed).
    // Pass `dst_axis_len = actual_fft_len / 2 + 1` when building a layout for `rfft_batch`.
    [[nodiscard]] static constexpr Result<FftBatchLayout> from_col_major(
        ArrayRef<usize> dims, usize axis, usize target_fft_len = 0, usize dst_axis_len = 0) noexcept {
        if (axis >= dims.size()) {
            return ErrorCode::InvalidArgument;
        }
        usize inner = 1;
        for (usize d = 0; d < axis; ++d) {
            inner = detail::sat_mul(inner, dims[d]);
        }
        usize outer = 1;
        for (usize d = axis + 1; d < dims.size(); ++d) {
            outer = detail::sat_mul(outer, dims[d]);
        }
        const usize in_len = dims[axis];
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_len = (dst_axis_len > 0) ? dst_axis_len : n;
        if (inner == 1) {
            return FftBatchLayout{
                .input_len = in_len,
                .fft_len = n,
                .elem_stride = 1,
                .dst_elem_stride = 1,
                .inner_count = 1,
                .inner_step = 1,
                .outer_count = outer,
                .outer_src_step = in_len,
                .outer_dst_step = out_len,
            };
        }
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = inner,
            .dst_elem_stride = inner,
            .inner_count = inner,
            .inner_step = 1,
            .outer_count = outer,
            .outer_src_step = detail::sat_mul(inner, in_len),
            .outer_dst_step = detail::sat_mul(inner, out_len),
        };
    }

    // Row-major N-D tensor with shape `dims` transforming along `axis` (0-indexed).
    [[nodiscard]] static constexpr Result<FftBatchLayout> from_row_major(
        ArrayRef<usize> dims, usize axis, usize target_fft_len = 0, usize dst_axis_len = 0) noexcept {
        if (axis >= dims.size()) {
            return ErrorCode::InvalidArgument;
        }
        usize outer = 1;
        for (usize d = 0; d < axis; ++d) {
            outer = detail::sat_mul(outer, dims[d]);
        }
        usize inner = 1;
        for (usize d = axis + 1; d < dims.size(); ++d) {
            inner = detail::sat_mul(inner, dims[d]);
        }
        const usize in_len = dims[axis];
        const usize n = (target_fft_len > 0) ? target_fft_len : in_len;
        const usize out_len = (dst_axis_len > 0) ? dst_axis_len : n;
        if (inner == 1) {
            return FftBatchLayout{
                .input_len = in_len,
                .fft_len = n,
                .elem_stride = 1,
                .dst_elem_stride = 1,
                .inner_count = 1,
                .inner_step = 1,
                .outer_count = outer,
                .outer_src_step = in_len,
                .outer_dst_step = out_len,
            };
        }
        return FftBatchLayout{
            .input_len = in_len,
            .fft_len = n,
            .elem_stride = inner,
            .dst_elem_stride = inner,
            .inner_count = inner,
            .inner_step = 1,
            .outer_count = outer,
            .outer_src_step = detail::sat_mul(inner, in_len),
            .outer_dst_step = detail::sat_mul(inner, out_len),
        };
    }
};

// Reusable 1-D FFT plan templated on scalar precision `T` (`f64` or `f32`).
template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
class FftPlan1DT {
public:
    using Real = T;
    using ComplexType = Complex<T>;

    FftPlan1DT() noexcept = default;
    FftPlan1DT(const FftPlan1DT&) = delete;
    FftPlan1DT& operator=(const FftPlan1DT&) = delete;

    FftPlan1DT(FftPlan1DT&& other) noexcept
        : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    FftPlan1DT& operator=(FftPlan1DT&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~FftPlan1DT() noexcept { destroy(); }

    // Creates a plan for transform length `n` (`1 <= n <= 2^30`).
    [[nodiscard]] static Result<FftPlan1DT> create(usize n, Allocator* alloc = nullptr);

    [[nodiscard]] Result<FftPlan1DT> clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] usize size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }
    [[nodiscard]] bool is_power_of_two() const noexcept;
    [[nodiscard]] bool is_smooth() const noexcept;
    [[nodiscard]] FftAlgorithm algorithm() const noexcept;
    [[nodiscard]] usize scratch_bytes() const noexcept;
    [[nodiscard]] Allocator* allocator() const noexcept { return m_alloc; }

    // --- 1-D Transforms (Thread-Local Scratch via keel::get_scratch) ---

    [[nodiscard]] Error exec_inplace(MutArrayRef<ComplexType> buf,
                                     FftDirection dir = FftDirection::Forward,
                                     FftNormalization norm = FftNormalization::Backward) const;

    [[nodiscard]] Error exec(ArrayRef<ComplexType> src, MutArrayRef<ComplexType> dst) const {
        return exec(src, FftDirection::Forward, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec(ArrayRef<ComplexType> src, FftDirection dir,
                             MutArrayRef<ComplexType> dst) const {
        return exec(src, dir, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutArrayRef<ComplexType> dst) const;

    [[nodiscard]] Error exec_rfft(ArrayRef<Real> real_src,
                                  MutArrayRef<ComplexType> half_spectrum_dst) const {
        return exec_rfft(real_src, FftNormalization::Backward, half_spectrum_dst);
    }
    [[nodiscard]] Error exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                                  MutArrayRef<ComplexType> half_spectrum_dst) const;

    [[nodiscard]] Error exec_real_to_complex(ArrayRef<Real> real_src,
                                             MutArrayRef<ComplexType> full_dst) const {
        return exec_real_to_complex(real_src, FftNormalization::Backward, full_dst);
    }
    [[nodiscard]] Error exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                             MutArrayRef<ComplexType> full_dst) const;

    [[nodiscard]] Error exec_irfft(ArrayRef<ComplexType> half_spectrum_src,
                                   MutArrayRef<Real> real_dst) const {
        return exec_irfft(half_spectrum_src, FftNormalization::Backward, real_dst);
    }
    [[nodiscard]] Error exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                   MutArrayRef<Real> real_dst) const;

    [[nodiscard]] Error exec_symmetric_ifft(ArrayRef<ComplexType> src,
                                            MutArrayRef<Real> real_dst) const {
        return exec_symmetric_ifft(src, FftNormalization::Backward, real_dst);
    }
    [[nodiscard]] Error exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                            MutArrayRef<Real> real_dst) const;

    // --- 1-D Transforms (Explicit Real-Time Arena Scratch) ---

    [[nodiscard]] Error exec_inplace(MutArrayRef<ComplexType> buf, FftDirection dir,
                                     FftNormalization norm, Arena& scratch) const;

    [[nodiscard]] Error exec(ArrayRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutArrayRef<ComplexType> dst, Arena& scratch) const;

    [[nodiscard]] Error exec_rfft(ArrayRef<Real> real_src, FftNormalization norm,
                                  MutArrayRef<ComplexType> half_spectrum_dst, Arena& scratch) const;

    [[nodiscard]] Error exec_real_to_complex(ArrayRef<Real> real_src, FftNormalization norm,
                                             MutArrayRef<ComplexType> full_dst, Arena& scratch) const;

    [[nodiscard]] Error exec_irfft(ArrayRef<ComplexType> half_spectrum_src, FftNormalization norm,
                                   MutArrayRef<Real> real_dst, Arena& scratch) const;

    [[nodiscard]] Error exec_symmetric_ifft(ArrayRef<ComplexType> src, FftNormalization norm,
                                            MutArrayRef<Real> real_dst, Arena& scratch) const;

    // --- Batched / Strided Transforms ---

    [[nodiscard]] Error exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                   MutArrayRef<ComplexType> dst) const {
        return exec_batch(src, layout, FftDirection::Forward, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                   FftDirection dir, MutArrayRef<ComplexType> dst) const {
        return exec_batch(src, layout, dir, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                   FftDirection dir, FftNormalization norm,
                                   MutArrayRef<ComplexType> dst) const;
    [[nodiscard]] Error exec_batch(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                   FftDirection dir, FftNormalization norm,
                                   MutArrayRef<ComplexType> dst, Arena& scratch) const;

    [[nodiscard]] Error exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        MutArrayRef<ComplexType> dst) const {
        return exec_batch_real(src, layout, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        FftNormalization norm, MutArrayRef<ComplexType> dst) const;
    [[nodiscard]] Error exec_batch_real(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        FftNormalization norm, MutArrayRef<ComplexType> dst,
                                        Arena& scratch) const;

    [[nodiscard]] Error exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        MutArrayRef<ComplexType> half_dst) const {
        return exec_batch_rfft(src, layout, FftNormalization::Backward, half_dst);
    }
    [[nodiscard]] Error exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        FftNormalization norm, MutArrayRef<ComplexType> half_dst) const;
    [[nodiscard]] Error exec_batch_rfft(ArrayRef<Real> src, const FftBatchLayout& layout,
                                        FftNormalization norm, MutArrayRef<ComplexType> half_dst,
                                        Arena& scratch) const;

    [[nodiscard]] Error exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                         MutArrayRef<Real> dst) const {
        return exec_batch_irfft(half_src, layout, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                         FftNormalization norm, MutArrayRef<Real> dst) const;
    [[nodiscard]] Error exec_batch_irfft(ArrayRef<ComplexType> half_src, const FftBatchLayout& layout,
                                         FftNormalization norm, MutArrayRef<Real> dst,
                                         Arena& scratch) const;

    [[nodiscard]] Error exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                                  MutArrayRef<Real> dst) const {
        return exec_batch_symmetric_ifft(src, layout, FftNormalization::Backward, dst);
    }
    [[nodiscard]] Error exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                                  FftNormalization norm, MutArrayRef<Real> dst) const;
    [[nodiscard]] Error exec_batch_symmetric_ifft(ArrayRef<ComplexType> src, const FftBatchLayout& layout,
                                                  FftNormalization norm, MutArrayRef<Real> dst,
                                                  Arena& scratch) const;

private:
    struct Impl;
    explicit FftPlan1DT(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class FftPlan1DT<f64>;
extern template class FftPlan1DT<f32>;

using FftPlan1D = FftPlan1DT<f64>;
using FftPlan1DF32 = FftPlan1DT<f32>;

static_assert(IsNothrowMoveConstructible<FftPlan1D> && IsNothrowDestructible<FftPlan1D>);
static_assert(IsNothrowMoveConstructible<FftPlan1DF32> && IsNothrowDestructible<FftPlan1DF32>);

// ============================================================================
// High-Level Stateless / Bounded-LRU Thread-Cached 1-D Transforms (f64 & f32)
// ============================================================================

[[nodiscard]] Error fft_1d_inplace(MutArrayRef<c64> buf,
                                   FftNormalization norm = FftNormalization::Backward,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error ifft_1d_inplace(MutArrayRef<c64> buf,
                                    FftNormalization norm = FftNormalization::Backward,
                                    Allocator* alloc = nullptr);

[[nodiscard]] Error fft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst,
                           Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_1d(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_1d(ArrayRef<c64> src, FftNormalization norm, MutArrayRef<c64> dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_1d(ArrayRef<c64> src, MutArrayRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return ifft_1d(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_1d_real(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> dst,
                                Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_1d_real(ArrayRef<f64> src, MutArrayRef<c64> dst,
                                       Allocator* alloc = nullptr) {
    return fft_1d_real(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error rfft_1d(ArrayRef<f64> src, FftNormalization norm, MutArrayRef<c64> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] inline Error rfft_1d(ArrayRef<f64> src, MutArrayRef<c64> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_1d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_1d(ArrayRef<c64> half_src, usize n, FftNormalization norm,
                             MutArrayRef<f64> dst, Allocator* alloc = nullptr);
[[nodiscard]] inline Error irfft_1d(ArrayRef<c64> half_src, usize n, MutArrayRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_1d(half_src, n, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error irfft_1d(ArrayRef<c64> half_src, FftNormalization norm,
                                    MutArrayRef<f64> dst, Allocator* alloc = nullptr) {
    return irfft_1d(half_src, dst.size(), norm, dst, alloc);
}
[[nodiscard]] inline Error irfft_1d(ArrayRef<c64> half_src, MutArrayRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_1d(half_src, dst.size(), FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_1d_symmetric(ArrayRef<c64> src, FftNormalization norm,
                                      MutArrayRef<f64> dst, Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_1d_symmetric(ArrayRef<c64> src, MutArrayRef<f64> dst,
                                             Allocator* alloc = nullptr) {
    return ifft_1d_symmetric(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_1d_inplace(MutArrayRef<c32> buf,
                                   FftNormalization norm = FftNormalization::Backward,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error ifft_1d_inplace(MutArrayRef<c32> buf,
                                    FftNormalization norm = FftNormalization::Backward,
                                    Allocator* alloc = nullptr);

[[nodiscard]] Error fft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst,
                           Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_1d(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_1d(ArrayRef<c32> src, FftNormalization norm, MutArrayRef<c32> dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_1d(ArrayRef<c32> src, MutArrayRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return ifft_1d(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_1d_real(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> dst,
                                Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_1d_real(ArrayRef<f32> src, MutArrayRef<c32> dst,
                                       Allocator* alloc = nullptr) {
    return fft_1d_real(src, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error rfft_1d(ArrayRef<f32> src, FftNormalization norm, MutArrayRef<c32> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] inline Error rfft_1d(ArrayRef<f32> src, MutArrayRef<c32> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_1d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_1d(ArrayRef<c32> half_src, usize n, FftNormalization norm,
                             MutArrayRef<f32> dst, Allocator* alloc = nullptr);
[[nodiscard]] inline Error irfft_1d(ArrayRef<c32> half_src, usize n, MutArrayRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_1d(half_src, n, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error irfft_1d(ArrayRef<c32> half_src, FftNormalization norm,
                                    MutArrayRef<f32> dst, Allocator* alloc = nullptr) {
    return irfft_1d(half_src, dst.size(), norm, dst, alloc);
}
[[nodiscard]] inline Error irfft_1d(ArrayRef<c32> half_src, MutArrayRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_1d(half_src, dst.size(), FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_1d_symmetric(ArrayRef<c32> src, FftNormalization norm,
                                      MutArrayRef<f32> dst, Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_1d_symmetric(ArrayRef<c32> src, MutArrayRef<f32> dst,
                                             Allocator* alloc = nullptr) {
    return ifft_1d_symmetric(src, FftNormalization::Backward, dst, alloc);
}

// ============================================================================
// High-Level Batched / Strided Multi-Dimensional Transforms (f64 & f32)
// ============================================================================

[[nodiscard]] Error fft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                              FftDirection dir, FftNormalization norm, MutArrayRef<c64> dst,
                              Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                                     FftDirection dir, MutArrayRef<c64> dst,
                                     Allocator* alloc = nullptr) {
    return fft_batch(src, layout, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                                     MutArrayRef<c64> dst, Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<c64> dst,
                                      Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_batch(ArrayRef<c64> src, const FftBatchLayout& layout,
                                      MutArrayRef<c64> dst, Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_batch_real(ArrayRef<f64> src, const FftBatchLayout& layout,
                                   FftNormalization norm, MutArrayRef<c64> dst,
                                   Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_batch_real(ArrayRef<f64> src, const FftBatchLayout& layout,
                                          MutArrayRef<c64> dst, Allocator* alloc = nullptr) {
    return fft_batch_real(src, layout, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error rfft_batch(ArrayRef<f64> src, const FftBatchLayout& layout,
                               FftNormalization norm, MutArrayRef<c64> half_dst,
                               Allocator* alloc = nullptr);
[[nodiscard]] inline Error rfft_batch(ArrayRef<f64> src, const FftBatchLayout& layout,
                                      MutArrayRef<c64> half_dst, Allocator* alloc = nullptr) {
    return rfft_batch(src, layout, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_batch(ArrayRef<c64> half_src, const FftBatchLayout& layout,
                                FftNormalization norm, MutArrayRef<f64> dst,
                                Allocator* alloc = nullptr);
[[nodiscard]] inline Error irfft_batch(ArrayRef<c64> half_src, const FftBatchLayout& layout,
                                       MutArrayRef<f64> dst, Allocator* alloc = nullptr) {
    return irfft_batch(half_src, layout, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_batch_symmetric(ArrayRef<c64> src, const FftBatchLayout& layout,
                                         FftNormalization norm, MutArrayRef<f64> dst,
                                         Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_batch_symmetric(ArrayRef<c64> src, const FftBatchLayout& layout,
                                                MutArrayRef<f64> dst, Allocator* alloc = nullptr) {
    return ifft_batch_symmetric(src, layout, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                              FftDirection dir, FftNormalization norm, MutArrayRef<c32> dst,
                              Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                                     FftDirection dir, MutArrayRef<c32> dst,
                                     Allocator* alloc = nullptr) {
    return fft_batch(src, layout, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                                     MutArrayRef<c32> dst, Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                                      FftNormalization norm, MutArrayRef<c32> dst,
                                      Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_batch(ArrayRef<c32> src, const FftBatchLayout& layout,
                                      MutArrayRef<c32> dst, Allocator* alloc = nullptr) {
    return fft_batch(src, layout, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error fft_batch_real(ArrayRef<f32> src, const FftBatchLayout& layout,
                                   FftNormalization norm, MutArrayRef<c32> dst,
                                   Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_batch_real(ArrayRef<f32> src, const FftBatchLayout& layout,
                                          MutArrayRef<c32> dst, Allocator* alloc = nullptr) {
    return fft_batch_real(src, layout, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error rfft_batch(ArrayRef<f32> src, const FftBatchLayout& layout,
                               FftNormalization norm, MutArrayRef<c32> half_dst,
                               Allocator* alloc = nullptr);
[[nodiscard]] inline Error rfft_batch(ArrayRef<f32> src, const FftBatchLayout& layout,
                                      MutArrayRef<c32> half_dst, Allocator* alloc = nullptr) {
    return rfft_batch(src, layout, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_batch(ArrayRef<c32> half_src, const FftBatchLayout& layout,
                                FftNormalization norm, MutArrayRef<f32> dst,
                                Allocator* alloc = nullptr);
[[nodiscard]] inline Error irfft_batch(ArrayRef<c32> half_src, const FftBatchLayout& layout,
                                       MutArrayRef<f32> dst, Allocator* alloc = nullptr) {
    return irfft_batch(half_src, layout, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] Error ifft_batch_symmetric(ArrayRef<c32> src, const FftBatchLayout& layout,
                                         FftNormalization norm, MutArrayRef<f32> dst,
                                         Allocator* alloc = nullptr);
[[nodiscard]] inline Error ifft_batch_symmetric(ArrayRef<c32> src, const FftBatchLayout& layout,
                                                MutArrayRef<f32> dst, Allocator* alloc = nullptr) {
    return ifft_batch_symmetric(src, layout, FftNormalization::Backward, dst, alloc);
}

// ============================================================================
// High-Level 2-D Transforms (Column-Major MatRef & Row-Major RowMatRef)
// ============================================================================

// --- Column-Major (`MatRef` / `MutMatRef`) f64 ---
[[nodiscard]] Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutMatRef<c64> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_2d(MatRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutMatRef<c64> dst, Arena& scratch);
[[nodiscard]] inline Error fft_2d(MatRef<c64> src, FftDirection dir, MutMatRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_2d(MatRef<c64> src, MutMatRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_2d(MatRef<c64> src, FftNormalization norm, MutMatRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_2d(MatRef<c64> src, FftNormalization norm, MutMatRef<c64> dst,
                                   Arena& scratch) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_2d(MatRef<c64> src, MutMatRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_2d_inplace(MutMatRef<c64> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_2d_inplace(MutMatRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutMatRef<c64> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutMatRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_2d(MatRef<f64> src, FftNormalization norm, MutMatRef<c64> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_2d(MatRef<f64> src, MutMatRef<c64> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_2d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_2d(MatRef<c64> half_src, FftNormalization norm, MutMatRef<f64> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_2d(MatRef<c64> half_src, MutMatRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_2d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- Row-Major (`RowMatRef` / `MutRowMatRef`) f64 ---
[[nodiscard]] Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutRowMatRef<c64> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_2d(RowMatRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutRowMatRef<c64> dst, Arena& scratch);
[[nodiscard]] inline Error fft_2d(RowMatRef<c64> src, FftDirection dir, MutRowMatRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_2d(RowMatRef<c64> src, MutRowMatRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_2d(RowMatRef<c64> src, FftNormalization norm, MutRowMatRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_2d(RowMatRef<c64> src, FftNormalization norm, MutRowMatRef<c64> dst,
                                   Arena& scratch) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_2d(RowMatRef<c64> src, MutRowMatRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_2d_inplace(MutRowMatRef<c64> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_2d_inplace(MutRowMatRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutRowMatRef<c64> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutRowMatRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_2d(RowMatRef<f64> src, FftNormalization norm, MutRowMatRef<c64> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_2d(RowMatRef<f64> src, MutRowMatRef<c64> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_2d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_2d(RowMatRef<c64> half_src, FftNormalization norm, MutRowMatRef<f64> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_2d(RowMatRef<c64> half_src, MutRowMatRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_2d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- Column-Major (`MatRef` / `MutMatRef`) f32 ---
[[nodiscard]] Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutMatRef<c32> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_2d(MatRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutMatRef<c32> dst, Arena& scratch);
[[nodiscard]] inline Error fft_2d(MatRef<c32> src, FftDirection dir, MutMatRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_2d(MatRef<c32> src, MutMatRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_2d(MatRef<c32> src, FftNormalization norm, MutMatRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_2d(MatRef<c32> src, FftNormalization norm, MutMatRef<c32> dst,
                                   Arena& scratch) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_2d(MatRef<c32> src, MutMatRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_2d_inplace(MutMatRef<c32> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_2d_inplace(MutMatRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutMatRef<c32> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutMatRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_2d(MatRef<f32> src, FftNormalization norm, MutMatRef<c32> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_2d(MatRef<f32> src, MutMatRef<c32> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_2d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_2d(MatRef<c32> half_src, FftNormalization norm, MutMatRef<f32> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_2d(MatRef<c32> half_src, MutMatRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_2d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- Row-Major (`RowMatRef` / `MutRowMatRef`) f32 ---
[[nodiscard]] Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutRowMatRef<c32> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_2d(RowMatRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutRowMatRef<c32> dst, Arena& scratch);
[[nodiscard]] inline Error fft_2d(RowMatRef<c32> src, FftDirection dir, MutRowMatRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_2d(RowMatRef<c32> src, MutRowMatRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_2d(RowMatRef<c32> src, FftNormalization norm, MutRowMatRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_2d(RowMatRef<c32> src, FftNormalization norm, MutRowMatRef<c32> dst,
                                   Arena& scratch) {
    return fft_2d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_2d(RowMatRef<c32> src, MutRowMatRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_2d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_2d_inplace(MutRowMatRef<c32> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_2d_inplace(MutRowMatRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutRowMatRef<c32> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_2d_inplace(MutRowMatRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_2d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_2d(RowMatRef<f32> src, FftNormalization norm, MutRowMatRef<c32> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_2d(RowMatRef<f32> src, MutRowMatRef<c32> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_2d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_2d(RowMatRef<c32> half_src, FftNormalization norm, MutRowMatRef<f32> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_2d(RowMatRef<c32> half_src, MutRowMatRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_2d(half_src, FftNormalization::Backward, dst, alloc);
}

// ============================================================================
// Reusable 3-D FFT Plans & High-Level 3-D Transforms (Col-Major & Row-Major)
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
class FftPlan3DT {
public:
    using Real = T;
    using ComplexType = Complex<T>;

    FftPlan3DT() noexcept = default;
    FftPlan3DT(const FftPlan3DT&) = delete;
    FftPlan3DT& operator=(const FftPlan3DT&) = delete;

    FftPlan3DT(FftPlan3DT&& other) noexcept
        : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    FftPlan3DT& operator=(FftPlan3DT&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~FftPlan3DT() noexcept { destroy(); }

    [[nodiscard]] static Result<FftPlan3DT> create(usize d0, usize d1, usize d2,
                                                   Allocator* alloc = nullptr);

    [[nodiscard]] Result<FftPlan3DT> clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] usize d0() const noexcept;
    [[nodiscard]] usize d1() const noexcept;
    [[nodiscard]] usize d2() const noexcept;
    [[nodiscard]] usize extent(usize axis) const noexcept;
    [[nodiscard]] StaticArray<usize, 3> shape() const noexcept;
    [[nodiscard]] usize size() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }
    [[nodiscard]] usize scratch_bytes() const noexcept;
    [[nodiscard]] Allocator* allocator() const noexcept { return m_alloc; }

    // --- Deterministic Zero-Allocation `Arena&` Overloads (Column-Major `VolRef`) ---

    [[nodiscard]] Error exec(VolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutVolRef<ComplexType> dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec(VolRef<ComplexType> src, FftDirection dir,
                             MutVolRef<ComplexType> dst, Arena& scratch) const noexcept {
        return exec(src, dir, FftNormalization::Backward, dst, scratch);
    }
    [[nodiscard]] Error exec(VolRef<ComplexType> src, MutVolRef<ComplexType> dst,
                             Arena& scratch) const noexcept {
        return exec(src, FftDirection::Forward, FftNormalization::Backward, dst, scratch);
    }

    [[nodiscard]] Error exec_inplace(MutVolRef<ComplexType> buf, FftDirection dir,
                                     FftNormalization norm, Arena& scratch) const noexcept {
        return exec(buf.as_ref(), dir, norm, buf, scratch);
    }
    [[nodiscard]] Error exec_inplace(MutVolRef<ComplexType> buf, FftDirection dir,
                                     Arena& scratch) const noexcept {
        return exec(buf.as_ref(), dir, FftNormalization::Backward, buf, scratch);
    }
    [[nodiscard]] Error exec_inplace(MutVolRef<ComplexType> buf, Arena& scratch) const noexcept {
        return exec(buf.as_ref(), FftDirection::Forward, FftNormalization::Backward, buf, scratch);
    }

    [[nodiscard]] Error exec_rfft(VolRef<Real> src, FftNormalization norm,
                                  MutVolRef<ComplexType> half_dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec_rfft(VolRef<Real> src, MutVolRef<ComplexType> half_dst,
                                  Arena& scratch) const noexcept {
        return exec_rfft(src, FftNormalization::Backward, half_dst, scratch);
    }

    [[nodiscard]] Error exec_irfft(VolRef<ComplexType> half_src, FftNormalization norm,
                                   MutVolRef<Real> dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec_irfft(VolRef<ComplexType> half_src, MutVolRef<Real> dst,
                                   Arena& scratch) const noexcept {
        return exec_irfft(half_src, FftNormalization::Backward, dst, scratch);
    }

    // --- Deterministic Zero-Allocation `Arena&` Overloads (Row-Major `RowVolRef`) ---

    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutRowVolRef<ComplexType> dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, FftDirection dir,
                             MutRowVolRef<ComplexType> dst, Arena& scratch) const noexcept {
        return exec(src, dir, FftNormalization::Backward, dst, scratch);
    }
    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, MutRowVolRef<ComplexType> dst,
                             Arena& scratch) const noexcept {
        return exec(src, FftDirection::Forward, FftNormalization::Backward, dst, scratch);
    }

    [[nodiscard]] Error exec_inplace(MutRowVolRef<ComplexType> buf, FftDirection dir,
                                     FftNormalization norm, Arena& scratch) const noexcept {
        return exec(buf.as_ref(), dir, norm, buf, scratch);
    }
    [[nodiscard]] Error exec_inplace(MutRowVolRef<ComplexType> buf, FftDirection dir,
                                     Arena& scratch) const noexcept {
        return exec(buf.as_ref(), dir, FftNormalization::Backward, buf, scratch);
    }
    [[nodiscard]] Error exec_inplace(MutRowVolRef<ComplexType> buf, Arena& scratch) const noexcept {
        return exec(buf.as_ref(), FftDirection::Forward, FftNormalization::Backward, buf, scratch);
    }

    [[nodiscard]] Error exec_rfft(RowVolRef<Real> src, FftNormalization norm,
                                  MutRowVolRef<ComplexType> half_dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec_rfft(RowVolRef<Real> src, MutRowVolRef<ComplexType> half_dst,
                                  Arena& scratch) const noexcept {
        return exec_rfft(src, FftNormalization::Backward, half_dst, scratch);
    }

    [[nodiscard]] Error exec_irfft(RowVolRef<ComplexType> half_src, FftNormalization norm,
                                   MutRowVolRef<Real> dst, Arena& scratch) const noexcept;
    [[nodiscard]] Error exec_irfft(RowVolRef<ComplexType> half_src, MutRowVolRef<Real> dst,
                                   Arena& scratch) const noexcept {
        return exec_irfft(half_src, FftNormalization::Backward, dst, scratch);
    }

    // --- Convenience Thread-Aware `Allocator*` Overloads (Column-Major `VolRef`) ---

    [[nodiscard]] Error exec(VolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutVolRef<ComplexType> dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec(VolRef<ComplexType> src, FftDirection dir,
                             MutVolRef<ComplexType> dst, Allocator* alloc = nullptr) const {
        return exec(src, dir, FftNormalization::Backward, dst, alloc);
    }
    [[nodiscard]] Error exec(VolRef<ComplexType> src, MutVolRef<ComplexType> dst,
                             Allocator* alloc = nullptr) const {
        return exec(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
    }

    [[nodiscard]] Error exec_inplace(MutVolRef<ComplexType> buf,
                                     FftDirection dir = FftDirection::Forward,
                                     FftNormalization norm = FftNormalization::Backward,
                                     Allocator* alloc = nullptr) const {
        return exec(buf.as_ref(), dir, norm, buf, alloc);
    }

    [[nodiscard]] Error exec_rfft(VolRef<Real> src, FftNormalization norm,
                                  MutVolRef<ComplexType> half_dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec_rfft(VolRef<Real> src, MutVolRef<ComplexType> half_dst,
                                  Allocator* alloc = nullptr) const {
        return exec_rfft(src, FftNormalization::Backward, half_dst, alloc);
    }

    [[nodiscard]] Error exec_irfft(VolRef<ComplexType> half_src, FftNormalization norm,
                                   MutVolRef<Real> dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec_irfft(VolRef<ComplexType> half_src, MutVolRef<Real> dst,
                                   Allocator* alloc = nullptr) const {
        return exec_irfft(half_src, FftNormalization::Backward, dst, alloc);
    }

    // --- Convenience Thread-Aware `Allocator*` Overloads (Row-Major `RowVolRef`) ---

    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, FftDirection dir, FftNormalization norm,
                             MutRowVolRef<ComplexType> dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, FftDirection dir,
                             MutRowVolRef<ComplexType> dst, Allocator* alloc = nullptr) const {
        return exec(src, dir, FftNormalization::Backward, dst, alloc);
    }
    [[nodiscard]] Error exec(RowVolRef<ComplexType> src, MutRowVolRef<ComplexType> dst,
                             Allocator* alloc = nullptr) const {
        return exec(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
    }

    [[nodiscard]] Error exec_inplace(MutRowVolRef<ComplexType> buf,
                                     FftDirection dir = FftDirection::Forward,
                                     FftNormalization norm = FftNormalization::Backward,
                                     Allocator* alloc = nullptr) const {
        return exec(buf.as_ref(), dir, norm, buf, alloc);
    }

    [[nodiscard]] Error exec_rfft(RowVolRef<Real> src, FftNormalization norm,
                                  MutRowVolRef<ComplexType> half_dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec_rfft(RowVolRef<Real> src, MutRowVolRef<ComplexType> half_dst,
                                  Allocator* alloc = nullptr) const {
        return exec_rfft(src, FftNormalization::Backward, half_dst, alloc);
    }

    [[nodiscard]] Error exec_irfft(RowVolRef<ComplexType> half_src, FftNormalization norm,
                                   MutRowVolRef<Real> dst, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec_irfft(RowVolRef<ComplexType> half_src, MutRowVolRef<Real> dst,
                                   Allocator* alloc = nullptr) const {
        return exec_irfft(half_src, FftNormalization::Backward, dst, alloc);
    }

private:
    struct Impl;
    explicit FftPlan3DT(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class FftPlan3DT<f64>;
extern template class FftPlan3DT<f32>;

using FftPlan3D = FftPlan3DT<f64>;
using FftPlan3DF32 = FftPlan3DT<f32>;

static_assert(IsNothrowMoveConstructible<FftPlan3D> && IsNothrowDestructible<FftPlan3D>);
static_assert(IsNothrowMoveConstructible<FftPlan3DF32> && IsNothrowDestructible<FftPlan3DF32>);

// --- High-Level 3-D Transforms: Column-Major (`VolRef` / `MutVolRef`) f64 ---
[[nodiscard]] Error fft_3d(VolRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutVolRef<c64> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_3d(VolRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutVolRef<c64> dst, Arena& scratch);
[[nodiscard]] inline Error fft_3d(VolRef<c64> src, FftDirection dir, MutVolRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_3d(VolRef<c64> src, MutVolRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_3d(VolRef<c64> src, FftNormalization norm, MutVolRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_3d(VolRef<c64> src, FftNormalization norm, MutVolRef<c64> dst,
                                   Arena& scratch) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_3d(VolRef<c64> src, MutVolRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_3d_inplace(MutVolRef<c64> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_3d_inplace(MutVolRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutVolRef<c64> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutVolRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_3d(VolRef<f64> src, FftNormalization norm, MutVolRef<c64> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_3d(VolRef<f64> src, FftNormalization norm, MutVolRef<c64> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_3d(VolRef<f64> src, MutVolRef<c64> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_3d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_3d(VolRef<c64> half_src, FftNormalization norm, MutVolRef<f64> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_3d(VolRef<c64> half_src, FftNormalization norm, MutVolRef<f64> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_3d(VolRef<c64> half_src, MutVolRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_3d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- High-Level 3-D Transforms: Row-Major (`RowVolRef` / `MutRowVolRef`) f64 ---
[[nodiscard]] Error fft_3d(RowVolRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutRowVolRef<c64> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_3d(RowVolRef<c64> src, FftDirection dir, FftNormalization norm,
                           MutRowVolRef<c64> dst, Arena& scratch);
[[nodiscard]] inline Error fft_3d(RowVolRef<c64> src, FftDirection dir, MutRowVolRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_3d(RowVolRef<c64> src, MutRowVolRef<c64> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_3d(RowVolRef<c64> src, FftNormalization norm, MutRowVolRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_3d(RowVolRef<c64> src, FftNormalization norm, MutRowVolRef<c64> dst,
                                   Arena& scratch) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_3d(RowVolRef<c64> src, MutRowVolRef<c64> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_3d_inplace(MutRowVolRef<c64> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_3d_inplace(MutRowVolRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutRowVolRef<c64> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutRowVolRef<c64> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_3d(RowVolRef<f64> src, FftNormalization norm, MutRowVolRef<c64> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_3d(RowVolRef<f64> src, FftNormalization norm, MutRowVolRef<c64> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_3d(RowVolRef<f64> src, MutRowVolRef<c64> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_3d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_3d(RowVolRef<c64> half_src, FftNormalization norm, MutRowVolRef<f64> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_3d(RowVolRef<c64> half_src, FftNormalization norm, MutRowVolRef<f64> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_3d(RowVolRef<c64> half_src, MutRowVolRef<f64> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_3d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- High-Level 3-D Transforms: Column-Major (`VolRef` / `MutVolRef`) f32 ---
[[nodiscard]] Error fft_3d(VolRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutVolRef<c32> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_3d(VolRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutVolRef<c32> dst, Arena& scratch);
[[nodiscard]] inline Error fft_3d(VolRef<c32> src, FftDirection dir, MutVolRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_3d(VolRef<c32> src, MutVolRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_3d(VolRef<c32> src, FftNormalization norm, MutVolRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_3d(VolRef<c32> src, FftNormalization norm, MutVolRef<c32> dst,
                                   Arena& scratch) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_3d(VolRef<c32> src, MutVolRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_3d_inplace(MutVolRef<c32> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_3d_inplace(MutVolRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutVolRef<c32> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutVolRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_3d(VolRef<f32> src, FftNormalization norm, MutVolRef<c32> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_3d(VolRef<f32> src, FftNormalization norm, MutVolRef<c32> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_3d(VolRef<f32> src, MutVolRef<c32> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_3d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_3d(VolRef<c32> half_src, FftNormalization norm, MutVolRef<f32> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_3d(VolRef<c32> half_src, FftNormalization norm, MutVolRef<f32> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_3d(VolRef<c32> half_src, MutVolRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_3d(half_src, FftNormalization::Backward, dst, alloc);
}

// --- High-Level 3-D Transforms: Row-Major (`RowVolRef` / `MutRowVolRef`) f32 ---
[[nodiscard]] Error fft_3d(RowVolRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutRowVolRef<c32> dst, Allocator* alloc = nullptr);
[[nodiscard]] Error fft_3d(RowVolRef<c32> src, FftDirection dir, FftNormalization norm,
                           MutRowVolRef<c32> dst, Arena& scratch);
[[nodiscard]] inline Error fft_3d(RowVolRef<c32> src, FftDirection dir, MutRowVolRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, dir, FftNormalization::Backward, dst, alloc);
}
[[nodiscard]] inline Error fft_3d(RowVolRef<c32> src, MutRowVolRef<c32> dst,
                                  Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Forward, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error ifft_3d(RowVolRef<c32> src, FftNormalization norm, MutRowVolRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, alloc);
}
[[nodiscard]] inline Error ifft_3d(RowVolRef<c32> src, FftNormalization norm, MutRowVolRef<c32> dst,
                                   Arena& scratch) {
    return fft_3d(src, FftDirection::Inverse, norm, dst, scratch);
}
[[nodiscard]] inline Error ifft_3d(RowVolRef<c32> src, MutRowVolRef<c32> dst,
                                   Allocator* alloc = nullptr) {
    return fft_3d(src, FftDirection::Inverse, FftNormalization::Backward, dst, alloc);
}

[[nodiscard]] inline Error fft_3d_inplace(MutRowVolRef<c32> buf,
                                          FftNormalization norm = FftNormalization::Backward,
                                          Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, alloc);
}
[[nodiscard]] inline Error fft_3d_inplace(MutRowVolRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Forward, norm, buf, scratch);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutRowVolRef<c32> buf,
                                           FftNormalization norm = FftNormalization::Backward,
                                           Allocator* alloc = nullptr) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, alloc);
}
[[nodiscard]] inline Error ifft_3d_inplace(MutRowVolRef<c32> buf, FftNormalization norm, Arena& scratch) {
    return fft_3d(buf.as_ref(), FftDirection::Inverse, norm, buf, scratch);
}

[[nodiscard]] Error rfft_3d(RowVolRef<f32> src, FftNormalization norm, MutRowVolRef<c32> half_dst,
                            Allocator* alloc = nullptr);
[[nodiscard]] Error rfft_3d(RowVolRef<f32> src, FftNormalization norm, MutRowVolRef<c32> half_dst,
                            Arena& scratch);
[[nodiscard]] inline Error rfft_3d(RowVolRef<f32> src, MutRowVolRef<c32> half_dst,
                                   Allocator* alloc = nullptr) {
    return rfft_3d(src, FftNormalization::Backward, half_dst, alloc);
}

[[nodiscard]] Error irfft_3d(RowVolRef<c32> half_src, FftNormalization norm, MutRowVolRef<f32> dst,
                             Allocator* alloc = nullptr);
[[nodiscard]] Error irfft_3d(RowVolRef<c32> half_src, FftNormalization norm, MutRowVolRef<f32> dst,
                             Arena& scratch);
[[nodiscard]] inline Error irfft_3d(RowVolRef<c32> half_src, MutRowVolRef<f32> dst,
                                    Allocator* alloc = nullptr) {
    return irfft_3d(half_src, FftNormalization::Backward, dst, alloc);
}

// ============================================================================
// High-Level N-D Transforms (Column-Major with Optional Per-Axis Pad/Crop)
// ============================================================================

[[nodiscard]] Error fft_nd_col_major(ArrayRef<c64> src, ArrayRef<usize> src_dims,
                                     FftDirection dir, FftNormalization norm,
                                     MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                                     Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_nd_col_major(ArrayRef<c64> src, ArrayRef<usize> src_dims,
                                            FftDirection dir, MutArrayRef<c64> dst,
                                            ArrayRef<usize> dst_dims,
                                            Allocator* alloc = nullptr) {
    return fft_nd_col_major(src, src_dims, dir, FftNormalization::Backward, dst, dst_dims, alloc);
}
[[nodiscard]] inline Error fft_nd_col_major(ArrayRef<c64> src, ArrayRef<usize> src_dims,
                                            MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                                            Allocator* alloc = nullptr) {
    return fft_nd_col_major(src, src_dims, FftDirection::Forward, FftNormalization::Backward,
                            dst, dst_dims, alloc);
}

[[nodiscard]] Error fft_nd_col_major(ArrayRef<c32> src, ArrayRef<usize> src_dims,
                                     FftDirection dir, FftNormalization norm,
                                     MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                                     Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_nd_col_major(ArrayRef<c32> src, ArrayRef<usize> src_dims,
                                            FftDirection dir, MutArrayRef<c32> dst,
                                            ArrayRef<usize> dst_dims,
                                            Allocator* alloc = nullptr) {
    return fft_nd_col_major(src, src_dims, dir, FftNormalization::Backward, dst, dst_dims, alloc);
}
[[nodiscard]] inline Error fft_nd_col_major(ArrayRef<c32> src, ArrayRef<usize> src_dims,
                                            MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                                            Allocator* alloc = nullptr) {
    return fft_nd_col_major(src, src_dims, FftDirection::Forward, FftNormalization::Backward,
                            dst, dst_dims, alloc);
}

[[nodiscard]] Error fft_nd_real_col_major(ArrayRef<f64> src, ArrayRef<usize> src_dims,
                                          FftDirection dir, FftNormalization norm,
                                          MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                                          Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_nd_real_col_major(ArrayRef<f64> src, ArrayRef<usize> src_dims,
                                                 FftNormalization norm, MutArrayRef<c64> dst,
                                                 ArrayRef<usize> dst_dims,
                                                 Allocator* alloc = nullptr) {
    return fft_nd_real_col_major(src, src_dims, FftDirection::Forward, norm, dst, dst_dims, alloc);
}
[[nodiscard]] inline Error fft_nd_real_col_major(ArrayRef<f64> src, ArrayRef<usize> src_dims,
                                                 MutArrayRef<c64> dst, ArrayRef<usize> dst_dims,
                                                 Allocator* alloc = nullptr) {
    return fft_nd_real_col_major(src, src_dims, FftDirection::Forward, FftNormalization::Backward,
                                 dst, dst_dims, alloc);
}

[[nodiscard]] Error fft_nd_real_col_major(ArrayRef<f32> src, ArrayRef<usize> src_dims,
                                          FftDirection dir, FftNormalization norm,
                                          MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                                          Allocator* alloc = nullptr);
[[nodiscard]] inline Error fft_nd_real_col_major(ArrayRef<f32> src, ArrayRef<usize> src_dims,
                                                 FftNormalization norm, MutArrayRef<c32> dst,
                                                 ArrayRef<usize> dst_dims,
                                                 Allocator* alloc = nullptr) {
    return fft_nd_real_col_major(src, src_dims, FftDirection::Forward, norm, dst, dst_dims, alloc);
}
[[nodiscard]] inline Error fft_nd_real_col_major(ArrayRef<f32> src, ArrayRef<usize> src_dims,
                                                 MutArrayRef<c32> dst, ArrayRef<usize> dst_dims,
                                                 Allocator* alloc = nullptr) {
    return fft_nd_real_col_major(src, src_dims, FftDirection::Forward, FftNormalization::Backward,
                                 dst, dst_dims, alloc);
}

// ============================================================================
// Reusable Orthonormal 1-D DCT Plans (DCT-I..IV & IDCT-I..IV) & Helpers
// ============================================================================

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
class DctPlan1DT {
public:
    using Real = T;

    DctPlan1DT() noexcept = default;
    DctPlan1DT(const DctPlan1DT&) = delete;
    DctPlan1DT& operator=(const DctPlan1DT&) = delete;

    DctPlan1DT(DctPlan1DT&& other) noexcept
        : m_impl(other.m_impl), m_alloc(other.m_alloc) {
        other.m_impl = nullptr;
        other.m_alloc = nullptr;
    }

    DctPlan1DT& operator=(DctPlan1DT&& other) noexcept {
        if (this != &other) {
            destroy();
            m_impl = other.m_impl;
            m_alloc = other.m_alloc;
            other.m_impl = nullptr;
            other.m_alloc = nullptr;
        }
        return *this;
    }

    ~DctPlan1DT() noexcept { destroy(); }

    [[nodiscard]] static Result<DctPlan1DT> create(usize n, DctKind kind = DctKind::Type2,
                                                   Allocator* alloc = nullptr);

    [[nodiscard]] Result<DctPlan1DT> clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] usize size() const noexcept;
    [[nodiscard]] DctKind kind() const noexcept;
    [[nodiscard]] bool empty() const noexcept { return m_impl == nullptr; }
    [[nodiscard]] usize scratch_bytes() const noexcept;
    [[nodiscard]] Allocator* allocator() const noexcept { return m_alloc; }

    // Deterministic zero-allocation execution on caller-supplied `Arena&`
    [[nodiscard]] Error exec_forward(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                     Arena& scratch) const noexcept;
    [[nodiscard]] Error exec_inverse(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                     Arena& scratch) const noexcept;

    // Convenience execution using thread-local scratch
    [[nodiscard]] Error exec_forward(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                     Allocator* alloc = nullptr) const;
    [[nodiscard]] Error exec_inverse(ArrayRef<Real> src, MutArrayRef<Real> dst,
                                     Allocator* alloc = nullptr) const;

private:
    struct Impl;
    explicit DctPlan1DT(Impl* impl, Allocator* alloc) noexcept : m_impl(impl), m_alloc(alloc) {}
    void destroy() noexcept;

    Impl* m_impl = nullptr;
    Allocator* m_alloc = nullptr;
};

extern template class DctPlan1DT<f64>;
extern template class DctPlan1DT<f32>;

using DctPlan1D = DctPlan1DT<f64>;
using DctPlan1DF32 = DctPlan1DT<f32>;

static_assert(IsNothrowMoveConstructible<DctPlan1D> && IsNothrowDestructible<DctPlan1D>);
static_assert(IsNothrowMoveConstructible<DctPlan1DF32> && IsNothrowDestructible<DctPlan1DF32>);

[[nodiscard]] Error dct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst,
                           DctKind kind = DctKind::Type2, Allocator* alloc = nullptr);
[[nodiscard]] Error dct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst,
                           DctKind kind, Arena& scratch);
[[nodiscard]] Error idct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst,
                            DctKind kind = DctKind::Type2, Allocator* alloc = nullptr);
[[nodiscard]] Error idct_1d(ArrayRef<f64> src, MutArrayRef<f64> dst,
                            DctKind kind, Arena& scratch);

[[nodiscard]] Error dct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst,
                           DctKind kind = DctKind::Type2, Allocator* alloc = nullptr);
[[nodiscard]] Error dct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst,
                           DctKind kind, Arena& scratch);
[[nodiscard]] Error idct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst,
                            DctKind kind = DctKind::Type2, Allocator* alloc = nullptr);
[[nodiscard]] Error idct_1d(ArrayRef<f32> src, MutArrayRef<f32> dst,
                            DctKind kind, Arena& scratch);

// ============================================================================
// Cache-Blocked SIMD 2-D Matrix Transpose (Out-of-Place & Rectangular In-Place)
// ============================================================================

[[nodiscard]] Error transpose_2d(MatRef<f64> src, MutMatRef<f64> dst) noexcept;
[[nodiscard]] Error transpose_2d(MatRef<f32> src, MutMatRef<f32> dst) noexcept;
[[nodiscard]] Error transpose_2d(MatRef<c64> src, MutMatRef<c64> dst) noexcept;
[[nodiscard]] Error transpose_2d(MatRef<c32> src, MutMatRef<c32> dst) noexcept;

[[nodiscard]] Error transpose_2d(RowMatRef<f64> src, MutRowMatRef<f64> dst) noexcept;
[[nodiscard]] Error transpose_2d(RowMatRef<f32> src, MutRowMatRef<f32> dst) noexcept;
[[nodiscard]] Error transpose_2d(RowMatRef<c64> src, MutRowMatRef<c64> dst) noexcept;
[[nodiscard]] Error transpose_2d(RowMatRef<c32> src, MutRowMatRef<c32> dst) noexcept;

[[nodiscard]] constexpr usize transpose_2d_inplace_scratch_bytes(usize rows, usize cols) noexcept {
    if (rows <= 1 || cols <= 1 || rows == cols) {
        return 0;
    }
    const usize total = detail::sat_mul(rows, cols);
    if (total == Limits<usize>::kMax) {
        return Limits<usize>::kMax;
    }
    const usize words = (total + 63) / 64;
    return detail::sat_mul(words, sizeof(u64)) + 64;
}

[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<f64> data, usize rows, usize cols,
                                         bool col_major, Arena& scratch) noexcept;
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<f32> data, usize rows, usize cols,
                                         bool col_major, Arena& scratch) noexcept;
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<c64> data, usize rows, usize cols,
                                         bool col_major, Arena& scratch) noexcept;
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<c32> data, usize rows, usize cols,
                                         bool col_major, Arena& scratch) noexcept;

[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<f64> data, usize rows, usize cols,
                                         bool col_major = true, Allocator* alloc = nullptr);
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<f32> data, usize rows, usize cols,
                                         bool col_major = true, Allocator* alloc = nullptr);
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<c64> data, usize rows, usize cols,
                                         bool col_major = true, Allocator* alloc = nullptr);
[[nodiscard]] Error transpose_2d_inplace(MutArrayRef<c32> data, usize rows, usize cols,
                                         bool col_major = true, Allocator* alloc = nullptr);

// ============================================================================
// Spectrum Shift Helpers (DC <-> Center, 1-D & 2-D, In-Place Safe)
// ============================================================================

template <typename T>
constexpr void fftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    keel::rotate_left(buf, (n + 1) / 2);
}

template <typename T>
constexpr void ifftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    keel::rotate_left(buf, n / 2);
}

template <typename T>
[[nodiscard]] constexpr Error fftshift_1d(detail::NonDeduced<ArrayRef<T>> src, MutArrayRef<T> dst) noexcept {
    const usize n = src.size();
    if (dst.size() != n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();
    if (src.data() == dst.data()) {
        fftshift_1d_inplace(dst);
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), n)) {
        return ErrorCode::InvalidArgument;
    }
    keel::rotate_copy(src, (n + 1) / 2, dst);
    return Error::ok();
}

template <typename T>
[[nodiscard]] constexpr Error ifftshift_1d(detail::NonDeduced<ArrayRef<T>> src, MutArrayRef<T> dst) noexcept {
    const usize n = src.size();
    if (dst.size() != n) {
        return ErrorCode::InvalidArgument;
    }
    if (n == 0) return Error::ok();
    if (src.data() == dst.data()) {
        ifftshift_1d_inplace(dst);
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), n)) {
        return ErrorCode::InvalidArgument;
    }
    keel::rotate_copy(src, n / 2, dst);
    return Error::ok();
}

template <typename T, IsMdLayout Layout>
constexpr void fftshift_2d_inplace(MutMdRef<T, 2, Layout> buf) noexcept {
    if (buf.empty()) return;
    const usize rows = buf.rows();
    const usize cols = buf.cols();
    const usize pr = (rows + 1) / 2;
    const usize pc = (cols + 1) / 2;
    MutArrayRef<T> flat = buf.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        if (rows > 1) {
            for (usize c = 0; c < cols; ++c) {
                keel::rotate_left(flat.slice(c * rows, rows), pr);
            }
        }
        keel::rotate_left(flat, pc * rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                keel::rotate_left(flat.slice(r * cols, cols), pc);
            }
        }
        keel::rotate_left(flat, pr * cols);
    }
}

template <typename T, IsMdLayout Layout>
constexpr void ifftshift_2d_inplace(MutMdRef<T, 2, Layout> buf) noexcept {
    if (buf.empty()) return;
    const usize rows = buf.rows();
    const usize cols = buf.cols();
    const usize pr = rows / 2;
    const usize pc = cols / 2;
    MutArrayRef<T> flat = buf.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        if (rows > 1) {
            for (usize c = 0; c < cols; ++c) {
                keel::rotate_left(flat.slice(c * rows, rows), pr);
            }
        }
        keel::rotate_left(flat, pc * rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                keel::rotate_left(flat.slice(r * cols, cols), pc);
            }
        }
        keel::rotate_left(flat, pr * cols);
    }
}

template <typename T, IsMdLayout Layout>
[[nodiscard]] constexpr Error fftshift_2d(
    detail::NonDeduced<MdRef<T, 2, Layout>> src, MutMdRef<T, 2, Layout> dst) noexcept {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = src.rows();
    const usize cols = src.cols();
    const usize total = src.size();
    if (src.data() == dst.data()) {
        fftshift_2d_inplace(dst);
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), total)) {
        return ErrorCode::InvalidArgument;
    }
    const usize pr = (rows + 1) / 2;
    const usize pc = (cols + 1) / 2;
    ArrayRef<T> src_flat = src.flat();
    MutArrayRef<T> dst_flat = dst.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            keel::rotate_copy(src_flat.slice(src_c * rows, rows), pr, dst_flat.slice(c * rows, rows));
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            keel::rotate_copy(src_flat.slice(src_r * cols, cols), pc, dst_flat.slice(r * cols, cols));
        }
    }
    return Error::ok();
}

template <typename T, IsMdLayout Layout>
[[nodiscard]] constexpr Error ifftshift_2d(
    detail::NonDeduced<MdRef<T, 2, Layout>> src, MutMdRef<T, 2, Layout> dst) noexcept {
    if (src.empty() && dst.empty()) return Error::ok();
    if (src.rows() != dst.rows() || src.cols() != dst.cols()) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = src.rows();
    const usize cols = src.cols();
    const usize total = src.size();
    if (src.data() == dst.data()) {
        ifftshift_2d_inplace(dst);
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), total)) {
        return ErrorCode::InvalidArgument;
    }
    const usize pr = rows / 2;
    const usize pc = cols / 2;
    ArrayRef<T> src_flat = src.flat();
    MutArrayRef<T> dst_flat = dst.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            keel::rotate_copy(src_flat.slice(src_c * rows, rows), pr, dst_flat.slice(c * rows, rows));
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            keel::rotate_copy(src_flat.slice(src_r * cols, cols), pc, dst_flat.slice(r * cols, cols));
        }
    }
    return Error::ok();
}

// Reconstruct a full conjugate-symmetric (Hermitian) 2-D column-major spectrum along `axis` (`0` = rows, `1` = cols).
// Zero-pads or truncates from `orig_len` (`in_rows` when `axis == 0`, `in_cols` when `axis == 1`) to `fft_len`,
// forces DC and even-Nyquist imaginary parts to zero, and mirrors `dst[L - k] = conj(dst[k])` for `k = 1..(L-1)/2`.
template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] constexpr Error enforce_hermitian_col_major(
    ArrayRef<Complex<T>> src,
    usize in_rows,
    usize in_cols,
    usize fft_len,
    u8 axis,
    MutArrayRef<Complex<T>> dst) noexcept {
    if (axis > 1u) {
        return ErrorCode::InvalidArgument;
    }
    const usize out_rows = (axis == 0u) ? fft_len : in_rows;
    const usize out_cols = (axis == 0u) ? in_cols : fft_len;
    const usize out_total = detail::sat_mul(out_rows, out_cols);
    const usize in_total = detail::sat_mul(in_rows, in_cols);
    if (src.size() < in_total || dst.size() < out_total) {
        return ErrorCode::InvalidArgument;
    }
    if (out_total == 0u) {
        return Error::ok();
    }
    const usize orig_len = (axis == 0u) ? in_rows : in_cols;
    const Complex<T>* sp = src.data();
    Complex<T>* dp = dst.data();

    if (axis == 0u) {
        const usize copy_len = keel::min(orig_len, fft_len);
        for (usize c = 0u; c < in_cols; ++c) {
            const Complex<T>* scol = sp + c * in_rows;
            Complex<T>* dcol = dp + c * out_rows;
            for (usize j = 0u; j < copy_len; ++j) dcol[j] = scol[j];
            for (usize j = copy_len; j < fft_len; ++j) dcol[j] = Complex<T>{};
            dcol[0] = Complex<T>(dcol[0].real(), T(0));
            for (usize k = 1u; k <= (fft_len - 1u) / 2u; ++k) {
                dcol[fft_len - k] = keel::conj(dcol[k]);
            }
            if (fft_len >= 2u && (fft_len & 1u) == 0u) {
                dcol[fft_len / 2u] = Complex<T>(dcol[fft_len / 2u].real(), T(0));
            }
        }
    } else {
        const usize copy_len = keel::min(orig_len, fft_len);
        for (usize j = 0u; j < copy_len; ++j) {
            const Complex<T>* scol = sp + j * in_rows;
            Complex<T>* dcol = dp + j * out_rows;
            for (usize r = 0u; r < in_rows; ++r) dcol[r] = scol[r];
        }
        for (usize j = copy_len; j < fft_len; ++j) {
            Complex<T>* dcol = dp + j * out_rows;
            for (usize r = 0u; r < in_rows; ++r) dcol[r] = Complex<T>{};
        }
        for (usize r = 0u; r < in_rows; ++r) {
            dp[r] = Complex<T>(dp[r].real(), T(0));
        }
        for (usize k = 1u; k <= (fft_len - 1u) / 2u; ++k) {
            const Complex<T>* pos = dp + k * out_rows;
            Complex<T>* neg = dp + (fft_len - k) * out_rows;
            for (usize r = 0u; r < in_rows; ++r) neg[r] = keel::conj(pos[r]);
        }
        if (fft_len >= 2u && (fft_len & 1u) == 0u) {
            Complex<T>* nyq = dp + (fft_len / 2u) * out_rows;
            for (usize r = 0u; r < in_rows; ++r) nyq[r] = Complex<T>(nyq[r].real(), T(0));
        }
    }
    return Error::ok();
}

// Enforce 2-D conjugate (Hermitian) symmetry Xh(r, c) = conj(Xh((M-r)%M, (N-c)%N))
// on a column-major in_rows x in_cols spectrum resized to out_rows x out_cols.
template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64>)
[[nodiscard]] constexpr Error enforce_hermitian_2d_col_major(
    ArrayRef<Complex<T>> src,
    usize in_rows,
    usize in_cols,
    usize out_rows,
    usize out_cols,
    MutArrayRef<Complex<T>> dst) noexcept {
    const usize in_total = detail::sat_mul(in_rows, in_cols);
    const usize out_total = detail::sat_mul(out_rows, out_cols);
    if (src.size() < in_total || dst.size() < out_total) {
        return ErrorCode::InvalidArgument;
    }
    if (out_total == 0u) {
        return Error::ok();
    }
    const Complex<T>* sp = src.data();
    Complex<T>* dp = dst.data();
    const usize copy_r = keel::min(in_rows, out_rows);
    const usize copy_c = keel::min(in_cols, out_cols);
    for (usize c = 0u; c < copy_c; ++c) {
        const Complex<T>* scol = sp + c * in_rows;
        Complex<T>* dcol = dp + c * out_rows;
        for (usize r = 0u; r < copy_r; ++r) dcol[r] = scol[r];
        for (usize r = copy_r; r < out_rows; ++r) dcol[r] = Complex<T>{};
    }
    for (usize c = copy_c; c < out_cols; ++c) {
        Complex<T>* dcol = dp + c * out_rows;
        for (usize r = 0u; r < out_rows; ++r) dcol[r] = Complex<T>{};
    }
    auto symSelfCol = [out_rows](Complex<T>* col) noexcept {
        col[0] = Complex<T>(col[0].real(), T(0));
        for (usize r = 1u; r <= (out_rows - 1u) / 2u; ++r) {
            col[out_rows - r] = keel::conj(col[r]);
        }
        if (out_rows >= 2u && (out_rows & 1u) == 0u) {
            col[out_rows / 2u] = Complex<T>(col[out_rows / 2u].real(), T(0));
        }
    };
    symSelfCol(dp);
    if (out_cols >= 2u && (out_cols & 1u) == 0u) {
        symSelfCol(dp + (out_cols / 2u) * out_rows);
    }
    for (usize c = 1u; c <= (out_cols - 1u) / 2u; ++c) {
        const Complex<T>* pos = dp + c * out_rows;
        Complex<T>* neg = dp + (out_cols - c) * out_rows;
        neg[0] = keel::conj(pos[0]);
        for (usize r = 1u; r < out_rows; ++r) {
            neg[out_rows - r] = keel::conj(pos[r]);
        }
    }
    return Error::ok();
}

// Cyclic half-spectrum shift (`fftshift` when `inverse == false`, `ifftshift` when `inverse == true`)
// along a single 0-based `axis` (`0`, `1`, or `2`) of a column-major `rows x cols x pages` 3-D volume.
template <typename T>
[[nodiscard]] constexpr Error fftshift_axis_col_major(
    detail::NonDeduced<ArrayRef<T>> src,
    usize rows,
    usize cols,
    usize pages,
    u8 axis,
    bool inverse,
    MutArrayRef<T> dst) noexcept {
    if (axis > 2u) {
        return ErrorCode::InvalidArgument;
    }
    const usize total = detail::sat_mul(detail::sat_mul(rows, cols), pages);
    if (src.size() < total || dst.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u) {
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), total)) {
        return ErrorCode::InvalidArgument;
    }
    auto pick_shift = [inverse](usize ext) constexpr noexcept -> usize {
        if (ext <= 1u) return 0u;
        return inverse ? (ext / 2u) : ((ext + 1u) / 2u);
    };
    const usize sr = (axis == 0u) ? pick_shift(rows) : 0u;
    const usize sc = (axis == 1u) ? pick_shift(cols) : 0u;
    const usize sp = (axis == 2u) ? pick_shift(pages) : 0u;
    const T* s = src.data();
    T* d = dst.data();
    for (usize p = 0u; p < pages; ++p) {
        const usize ps = sp ? ((p + sp) % pages) : p;
        for (usize c = 0u; c < cols; ++c) {
            const usize cs = sc ? ((c + sc) % cols) : c;
            const T* scol = s + rows * (cs + cols * ps);
            T* dcol = d + rows * (c + cols * p);
            if (sr == 0u) {
                for (usize r = 0u; r < rows; ++r) dcol[r] = scol[r];
            } else {
                keel::rotate_copy(ArrayRef<T>(scol, rows), sr, MutArrayRef<T>(dcol, rows));
            }
        }
    }
    return Error::ok();
}

// Cyclic half-spectrum shift across ALL non-singleton axes of a column-major `rows x cols x pages` 3-D volume.
template <typename T>
[[nodiscard]] inline Error fftshift_3d_col_major(
    detail::NonDeduced<ArrayRef<T>> src,
    usize rows,
    usize cols,
    usize pages,
    bool inverse,
    MutArrayRef<T> dst,
    Allocator* alloc = nullptr) {
    const usize total = detail::sat_mul(detail::sat_mul(rows, cols), pages);
    if (src.size() < total || dst.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u) {
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<T> buf(total, scratch.allocator());
    keel::copy_n(src.data(), total, buf.data());
    T* cur = buf.data();
    T* nxt = dst.data();
    if (rows > 1u) {
        KEEL_TRY(fftshift_axis_col_major<T>(ArrayRef<T>(cur, total), rows, cols, pages, 0u, inverse, MutArrayRef<T>(nxt, total)));
        keel::swap(cur, nxt);
    }
    if (cols > 1u) {
        KEEL_TRY(fftshift_axis_col_major<T>(ArrayRef<T>(cur, total), rows, cols, pages, 1u, inverse, MutArrayRef<T>(nxt, total)));
        keel::swap(cur, nxt);
    }
    if (pages > 1u) {
        KEEL_TRY(fftshift_axis_col_major<T>(ArrayRef<T>(cur, total), rows, cols, pages, 2u, inverse, MutArrayRef<T>(nxt, total)));
        keel::swap(cur, nxt);
    }
    if (cur != dst.data()) {
        keel::copy_n(cur, total, dst.data());
    }
    return Error::ok();
}

// Cyclic half-spectrum shift (`fftshift` when `inverse == false`, `ifftshift` when `inverse == true`)
// along a single 0-based `axis` of a column-major N-D tensor with shape `dims`.
// Axes with `axis >= dims.size()` or `dims[axis] <= 1` act as trailing singletons (no-op copy).
template <typename T>
[[nodiscard]] constexpr Error fftshift_axis_nd_col_major(
    detail::NonDeduced<ArrayRef<T>> src,
    ArrayRef<usize> dims,
    usize axis,
    bool inverse,
    MutArrayRef<T> dst) noexcept {
    if (dims.empty()) {
        return ErrorCode::InvalidArgument;
    }
    usize total = 1u;
    for (usize k = 0u; k < dims.size(); ++k) {
        total = detail::sat_mul(total, dims[k]);
    }
    if (src.size() < total || dst.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u) {
        return Error::ok();
    }
    if (!detail::ranges_disjoint(src.data(), dst.data(), total)) {
        return ErrorCode::InvalidArgument;
    }
    if (axis >= dims.size() || dims[axis] <= 1u) {
        keel::copy_n(src.data(), total, dst.data());
        return Error::ok();
    }
    usize inner = 1u;
    for (usize k = 0u; k < axis; ++k) {
        inner *= dims[k];
    }
    const usize extent = dims[axis];
    usize outer = 1u;
    for (usize k = axis + 1u; k < dims.size(); ++k) {
        outer *= dims[k];
    }
    if (inner == 1u) {
        return fftshift_axis_col_major<T>(src, extent, outer, 1u, 0u, inverse, dst);
    }
    return fftshift_axis_col_major<T>(src, inner, extent, outer, 1u, inverse, dst);
}

// Cyclic half-spectrum shift across ALL non-singleton axes of a column-major N-D tensor with shape `dims`.
template <typename T>
[[nodiscard]] inline Error fftshift_nd_col_major(
    detail::NonDeduced<ArrayRef<T>> src,
    ArrayRef<usize> dims,
    bool inverse,
    MutArrayRef<T> dst,
    Allocator* alloc = nullptr) {
    if (dims.empty()) {
        return ErrorCode::InvalidArgument;
    }
    usize total = 1u;
    usize active_axes = 0u;
    for (usize k = 0u; k < dims.size(); ++k) {
        total = detail::sat_mul(total, dims[k]);
        if (dims[k] > 1u) ++active_axes;
    }
    if (src.size() < total || dst.size() < total) {
        return ErrorCode::InvalidArgument;
    }
    if (total == 0u) {
        return Error::ok();
    }
    if (active_axes == 0u) {
        if (src.data() != dst.data()) {
            keel::copy_n(src.data(), total, dst.data());
        }
        return Error::ok();
    }
    ArenaTemp scratch = keel::get_scratch(alloc);
    auto make_buf = [&]() {
        if constexpr (IsTriviallyCopyable<T>) {
            return Array<T>::uninit(total, scratch.allocator());
        } else {
            return Array<T>(total, scratch.allocator());
        }
    };
    Array<T> buf = make_buf();
    keel::copy_n(src.data(), total, buf.data());
    T* cur = buf.data();
    T* nxt = dst.data();
    if (cur == nxt) {
        Array<T> tmp = make_buf();
        nxt = tmp.data();
        for (usize k = 0u; k < dims.size(); ++k) {
            if (dims[k] > 1u) {
                KEEL_TRY(fftshift_axis_nd_col_major<T>(
                    ArrayRef<T>(cur, total), dims, k, inverse, MutArrayRef<T>(nxt, total)));
                keel::swap(cur, nxt);
            }
        }
        if (cur != dst.data()) {
            keel::copy_n(cur, total, dst.data());
        }
        return Error::ok();
    }
    for (usize k = 0u; k < dims.size(); ++k) {
        if (dims[k] > 1u) {
            KEEL_TRY(fftshift_axis_nd_col_major<T>(
                ArrayRef<T>(cur, total), dims, k, inverse, MutArrayRef<T>(nxt, total)));
            keel::swap(cur, nxt);
        }
    }
    if (cur != dst.data()) {
        keel::copy_n(cur, total, dst.data());
    }
    return Error::ok();
}

// ============================================================================
// Thread Pool Concurrency Control
// ============================================================================

#define KEEL_FFT_HAS_THREAD_API 1

// Configure maximum worker threads used by `keel::fft` (`0` selects physical CPU cores automatically, `1` runs single-threaded).
// Explicit `Arena& scratch` overloads always execute deterministically on the calling thread.
void set_num_threads(u32 num_threads) noexcept;

// Returns effective worker thread count configured for `keel::fft` (`>= 1`).
[[nodiscard]] u32 get_num_threads() noexcept;

} // namespace keel::fft
