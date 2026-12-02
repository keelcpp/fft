#pragma once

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
constexpr void reverse_slice(MutArrayRef<T> s) noexcept {
    usize lo = 0;
    usize hi = s.size();
    while (lo + 1 < hi) {
        --hi;
        const T tmp = s[lo];
        s[lo] = s[hi];
        s[hi] = tmp;
        ++lo;
    }
}

template <typename T>
constexpr void rotate_left_inplace(MutArrayRef<T> buf, usize pivot) noexcept {
    const usize n = buf.size();
    if (n <= 1 || pivot == 0 || pivot >= n) return;
    reverse_slice(buf.slice(0, pivot));
    reverse_slice(buf.slice(pivot, n - pivot));
    reverse_slice(buf);
}

template <typename T>
constexpr void swap_blocks(MutArrayRef<T> a, MutArrayRef<T> b) noexcept {
    const usize len = a.size();
    for (usize i = 0; i < len; ++i) {
        const T tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

template <typename T>
constexpr void reverse_blocks(MutArrayRef<T> buf, usize block_count, usize block_len) noexcept {
    usize lo = 0;
    usize hi = block_count;
    while (lo + 1 < hi) {
        --hi;
        swap_blocks(buf.slice(lo * block_len, block_len),
                    buf.slice(hi * block_len, block_len));
        ++lo;
    }
}

template <typename T>
constexpr void rotate_blocks_left_inplace(
    MutArrayRef<T> buf, usize block_count, usize pivot_block, usize block_len) noexcept {
    if (block_count <= 1 || pivot_block == 0 || pivot_block >= block_count || block_len == 0) return;
    reverse_blocks(buf, pivot_block, block_len);
    reverse_blocks(buf.slice(pivot_block * block_len, (block_count - pivot_block) * block_len),
                   block_count - pivot_block, block_len);
    reverse_blocks(buf, block_count, block_len);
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
// Spectrum Shift Helpers (DC <-> Center, 1-D & 2-D, In-Place Safe)
// ============================================================================

template <typename T>
constexpr void fftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    detail::rotate_left_inplace(buf, (n + 1) / 2);
}

template <typename T>
constexpr void ifftshift_1d_inplace(MutArrayRef<T> buf) noexcept {
    const usize n = buf.size();
    if (n <= 1) return;
    detail::rotate_left_inplace(buf, n / 2);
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
    if (!(dst.data() + n <= src.data() || src.data() + n <= dst.data())) {
        return ErrorCode::InvalidArgument;
    }
    const usize pivot = (n + 1) / 2;
    const usize tail = n - pivot;
    for (usize i = 0; i < tail; ++i) {
        dst[i] = src[pivot + i];
    }
    for (usize i = 0; i < pivot; ++i) {
        dst[tail + i] = src[i];
    }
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
    if (!(dst.data() + n <= src.data() || src.data() + n <= dst.data())) {
        return ErrorCode::InvalidArgument;
    }
    const usize pivot = n / 2;
    const usize tail = n - pivot;
    for (usize i = 0; i < tail; ++i) {
        dst[i] = src[pivot + i];
    }
    for (usize i = 0; i < pivot; ++i) {
        dst[tail + i] = src[i];
    }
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
                detail::rotate_left_inplace(flat.slice(c * rows, rows), pr);
            }
        }
        detail::rotate_blocks_left_inplace(flat, cols, pc, rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                detail::rotate_left_inplace(flat.slice(r * cols, cols), pc);
            }
        }
        detail::rotate_blocks_left_inplace(flat, rows, pr, cols);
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
                detail::rotate_left_inplace(flat.slice(c * rows, rows), pr);
            }
        }
        detail::rotate_blocks_left_inplace(flat, cols, pc, rows);
    } else {
        if (cols > 1) {
            for (usize r = 0; r < rows; ++r) {
                detail::rotate_left_inplace(flat.slice(r * cols, cols), pc);
            }
        }
        detail::rotate_blocks_left_inplace(flat, rows, pr, cols);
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
    if (!(dst.data() + total <= src.data() || src.data() + total <= dst.data())) {
        return ErrorCode::InvalidArgument;
    }
    const usize pr = (rows + 1) / 2;
    const usize pc = (cols + 1) / 2;
    ArrayRef<T> src_flat = src.flat();
    MutArrayRef<T> dst_flat = dst.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            KEEL_ASSERT(fftshift_1d<T>(src_flat.slice(src_c * rows, rows), dst_flat.slice(c * rows, rows)).is_ok());
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            KEEL_ASSERT(fftshift_1d<T>(src_flat.slice(src_r * cols, cols), dst_flat.slice(r * cols, cols)).is_ok());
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
    if (!(dst.data() + total <= src.data() || src.data() + total <= dst.data())) {
        return ErrorCode::InvalidArgument;
    }
    const usize pr = rows / 2;
    const usize pc = cols / 2;
    ArrayRef<T> src_flat = src.flat();
    MutArrayRef<T> dst_flat = dst.flat();
    if constexpr (IsSame<Layout, LayoutLeft>) {
        for (usize c = 0; c < cols; ++c) {
            const usize src_c = (c + pc < cols) ? (c + pc) : (c + pc - cols);
            KEEL_ASSERT(ifftshift_1d<T>(src_flat.slice(src_c * rows, rows), dst_flat.slice(c * rows, rows)).is_ok());
        }
    } else {
        for (usize r = 0; r < rows; ++r) {
            const usize src_r = (r + pr < rows) ? (r + pr) : (r + pr - rows);
            KEEL_ASSERT(ifftshift_1d<T>(src_flat.slice(src_r * cols, cols), dst_flat.slice(r * cols, cols)).is_ok());
        }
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
